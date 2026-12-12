// pattern: Functional Core

use crate::{ContentDescription, OamdElement, OamdError, OamdPayload, ObjectUpdate};
use openjoc_bitio::{BitRead, BitReader};

const SAMPLE_OFFSETS: [u16; 4] = [8, 16, 18, 24];
const RAMP_DURATIONS: [u16; 16] = [
    32, 64, 128, 256, 320, 480, 1000, 1001, 1024, 1600, 1601, 1602, 1920, 2000, 2002, 2048,
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MetadataBlockTiming {
    pub start_sample: u16,
    pub ramp_duration: u16,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MetadataTiming {
    pub sample_offset: u16,
    pub blocks: Vec<MetadataBlockTiming>,
}

/// Decoder-interface timing from clause 4.4, including codec-frame position.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TimedMetadataBlock {
    pub start_sample: u16,
    pub frame_offset: u64,
    pub ramp_duration: u16,
}

/// The single resolved update carried over from the preceding access unit.
/// A discontinuity starts with no history. At EOS any remaining update lies
/// outside the decoded audio and is discarded with the state.
#[derive(Clone, Debug, Default)]
pub struct EmdfTimingState {
    pending: Option<PendingUpdate>,
}

#[derive(Clone, Debug)]
struct PendingUpdate {
    next_sequence: u16,
    timing: MetadataBlockTiming,
    objects: Vec<ObjectUpdate>,
}

impl EmdfTimingState {
    /// Project the observed offset-bearing object element onto the current AU.
    /// TS 102 366 H.2.2.3.2 locates the payload's first applicable sample.
    /// TS 103 420 §5.3.2 locates each update relative to that origin.
    /// The caller commits the returned state only after accepting the frame.
    pub fn align(
        &self,
        payload: &mut OamdPayload,
        sample_offset: Option<u16>,
        sequence_count: u16,
    ) -> Result<Self, OamdError> {
        const FRAME: u16 = 1536;
        let prior = self
            .pending
            .as_ref()
            .filter(|p| p.next_sequence == sequence_count);
        let Some(offset) = sample_offset else {
            return if prior.is_some() {
                Err(OamdError::UnsupportedEmdfTiming)
            } else {
                Ok(Self::default())
            };
        };

        // An object update already includes all resolved reuse decisions.
        // Only the observed single-element layout has no other timed elements
        // (e.g. trim or divergence) that would also need to move with it.
        let [element] = payload.elements.as_mut_slice() else {
            return Err(OamdError::UnsupportedEmdfTiming);
        };
        let OamdElement::Objects(objects) = &mut element.element else {
            return Err(OamdError::UnsupportedEmdfTiming);
        };
        let blocks = &mut objects.timing.blocks;
        if sequence_count > 1023
            || offset != 1312
            || payload.prefix.syntax_version != 0
            || payload.prefix.object_count != 16
            || !matches!(
                payload.prefix.content,
                ContentDescription::DynamicOnly { lfe_present: true }
            )
            || payload.prefix.alternate_object_data_present
            || objects.objects.len() != 16
            || objects
                .objects
                .iter()
                .any(|updates| updates.len() != blocks.len())
        {
            return Err(OamdError::UnsupportedEmdfTiming);
        }

        // The initial pair straddles a frame boundary. Following AUs each
        // supply one update for the next frame. Never wrap it into this AU.
        let boundary = FRAME - offset;
        let late = match blocks.as_slice() {
            [late] => *late,
            [early, late] if prior.is_none() && early.start_sample < boundary => *late,
            _ => return Err(OamdError::UnsupportedEmdfTiming),
        };
        if !(boundary..FRAME).contains(&late.start_sample) {
            return Err(OamdError::UnsupportedEmdfTiming);
        }
        blocks.pop();
        let mut next_objects = Vec::with_capacity(objects.objects.len());
        for lane in &mut objects.objects {
            next_objects.push(lane.pop().ok_or(OamdError::UnsupportedEmdfTiming)?);
        }
        if let Some(prev) = prior {
            blocks.push(prev.timing);
            for (lane, update) in objects.objects.iter_mut().zip(&prev.objects) {
                lane.push(update.clone());
            }
        } else if let Some(first) = blocks.first_mut() {
            first.start_sample += offset;
        }
        if let Some(first) = blocks.first() {
            objects.timing.sample_offset = first.start_sample % 32;
        }
        Ok(Self {
            pending: Some(PendingUpdate {
                next_sequence: if sequence_count == 1023 {
                    1
                } else {
                    sequence_count + 1
                },
                timing: MetadataBlockTiming {
                    start_sample: late.start_sample - boundary,
                    ramp_duration: late.ramp_duration,
                },
                objects: next_objects,
            }),
        })
    }
}

/// Cross-frame timing state mandated by clause 5.3.2.
#[derive(Clone, Debug, Default)]
pub struct MetadataTimelineState {
    frame_offset: u64,
}

impl MetadataTimelineState {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.frame_offset = 0;
    }

    /// Decodes one frame's timing and advances the frame offset atomically.
    ///
    /// # Errors
    /// Returns [`OamdError`] for invalid syntax or frame-offset overflow.
    pub fn decode_frame(&mut self, payload: &[u8]) -> Result<Vec<TimedMetadataBlock>, OamdError> {
        let timing = parse_metadata_timing(payload)?;
        let next = self
            .frame_offset
            .checked_add(1536)
            .ok_or(OamdError::FrameOffsetOverflow)?;
        let blocks = timing
            .blocks
            .into_iter()
            .map(|block| TimedMetadataBlock {
                start_sample: block.start_sample,
                frame_offset: self.frame_offset,
                ramp_duration: block.ramp_duration,
            })
            .collect();
        self.frame_offset = next;
        Ok(blocks)
    }
}

/// Decodes clauses 5.5.6 and 5.5.7 timing syntax.
///
/// # Errors
/// Returns [`OamdError`] for truncation or reserved sample-offset coding.
pub fn parse_metadata_timing(payload: &[u8]) -> Result<MetadataTiming, OamdError> {
    let mut reader = BitReader::new(payload);
    parse_metadata_timing_reader(&mut reader)
}

pub(crate) fn parse_metadata_timing_reader(
    reader: &mut impl BitRead,
) -> Result<MetadataTiming, OamdError> {
    let sample_offset = match reader.read_bits(2)? {
        0 => 0,
        1 => SAMPLE_OFFSETS[usize::try_from(reader.read_bits(2)?)?],
        2 => u16::try_from(reader.read_bits(5)?)?,
        3 => return Err(OamdError::ReservedSampleOffsetCode),
        _ => unreachable!(),
    };
    let count = usize::try_from(reader.read_bits(3)?)? + 1;
    let mut blocks = Vec::with_capacity(count);
    for _ in 0..count {
        let factor = u16::try_from(reader.read_bits(6)?)?;
        let ramp_duration = match reader.read_bits(2)? {
            0 => 0,
            1 => 512,
            2 => 1536,
            3 if reader.read_bit()? => RAMP_DURATIONS[usize::try_from(reader.read_bits(4)?)?],
            3 => u16::try_from(reader.read_bits(11)?)?,
            _ => unreachable!(),
        };
        blocks.push(MetadataBlockTiming {
            start_sample: sample_offset + 32 * factor,
            ramp_duration,
        });
    }
    Ok(MetadataTiming {
        sample_offset,
        blocks,
    })
}
