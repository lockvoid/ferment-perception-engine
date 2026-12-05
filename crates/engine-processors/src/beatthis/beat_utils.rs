//! Constant beat grid from detected beats, ported line for line from Mixxx
//! `src/track/beatutils.cpp` (`BeatUtils`, mixxxdj/mixxx): constant regions of
//! the detected beats, the longest region extended over neighbours with an
//! unambiguous beat count, a BPM rounded inside the phase tolerance, and the
//! phase averaged over the beats on the grid.
//!
//! Mixxx counts frames; this port counts seconds, so every
//! `value * sampleRate` of the original is `value` here. An invalid
//! `mixxx::Bpm` is `None`.

/// When ironing the grid for long sequences of const tempo we use a 25 ms
/// tolerance because this small of a difference is inaudible. This is
/// > 2 * 12 ms, the step width of the QM beat detector.
pub const MAX_SECS_PHASE_ERROR: f64 = 0.025;
/// This is set to avoid to use a constant region during an offset shift.
/// That happens for instance when the beat instrument changes.
pub const MAX_SECS_PHASE_ERROR_SUM: f64 = 0.1;
pub const MAX_OUTLIERS_COUNT: usize = 1;
pub const MIN_REGION_BEAT_COUNT: i64 = 16;
/// `getBeats` protection against tiny beats due rounding: 100 frames at
/// 44.1 kHz.
const BEATS_EPSILON_SECONDS: f64 = 100.0 / 44_100.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstRegion {
    pub first_beat: f64,
    pub beat_length: f64,
}

/// `mixxx::Bpm::isValid`.
fn valid(bpm: f64) -> Option<f64> {
    (bpm.is_finite() && bpm > 0.0).then_some(bpm)
}

/// `BeatUtils::calculateAverageBpm`.
#[must_use]
pub fn calculate_average_bpm(number_of_beats: usize, lower: f64, upper: f64) -> Option<f64> {
    let seconds = upper - lower;
    if number_of_beats < 1 {
        return None;
    }
    valid(60.0 * number_of_beats as f64 / seconds)
}

/// `BeatUtils::calculateBpm`.
#[must_use]
pub fn calculate_bpm(beats: &[f64]) -> Option<f64> {
    if beats.len() < 2 {
        return None;
    }
    // If we don't have enough beats for our regular approach, just divide the #
    // of beats by the duration in minutes.
    if (beats.len() as i64) < MIN_REGION_BEAT_COUNT {
        return calculate_average_bpm(beats.len() - 1, beats[0], beats[beats.len() - 1]);
    }
    let constant_regions = retrieve_const_regions(beats);
    make_const_bpm(&constant_regions, None)
}

/// `BeatUtils::retrieveConstRegions`.
#[must_use]
pub fn retrieve_const_regions(coarse_beats: &[f64]) -> Vec<ConstRegion> {
    if coarse_beats.len() < 2 {
        // Cannot infer a tempo for less than 2 beats
        return Vec::new();
    }

    // The QM Beat detector has a step size of 512 frames @ 44100 Hz. This means that
    // Single beats have has a jitter of +- 12 ms around the actual position.
    // Expressed in BPM it means we have for instance steps of these BPM value around 120 BPM
    // 117.454 - 120.185 - 123.046 - 126.048
    // A pure electronic 120.000 BPM track will have many 120,185 BPM beats and a few
    // 117,454 BPM beats to adjust the collected offset.
    // This function irons these adjustment beats by adjusting every beat to the average of
    // a likely constant region.

    // Therefore we loop through the coarse beats and calculate the average beat
    // length from the first beat.
    // A inner loop checks for outliers using the momentary average as beat length.
    // once we have found an average with only single outliers, we store the beats using the
    // current average to adjust them by up to +-12 ms.
    // Than we start with the region from the found beat to the end.

    let max_phase_error = MAX_SECS_PHASE_ERROR;
    let max_phase_error_sum = MAX_SECS_PHASE_ERROR_SUM;
    let mut left_index = 0;
    let mut right_index = coarse_beats.len() - 1;

    let mut constant_regions = Vec::new();
    while left_index < coarse_beats.len() - 1 {
        debug_assert!(right_index > left_index);
        let mean_beat_length = (coarse_beats[right_index] - coarse_beats[left_index])
            / (right_index - left_index) as f64;
        let mut outliers_count = 0;
        let mut ironed_beat = coarse_beats[left_index];
        let mut phase_error_sum = 0.0;
        let mut i = left_index + 1;
        while i <= right_index {
            ironed_beat += mean_beat_length;
            let phase_error = ironed_beat - coarse_beats[i];
            phase_error_sum += phase_error;
            if phase_error.abs() > max_phase_error {
                outliers_count += 1;
                if outliers_count > MAX_OUTLIERS_COUNT || i == left_index + 1 {
                    // the first beat must not be an outlier.
                    // region is not const.
                    break;
                }
            }
            if phase_error_sum.abs() > max_phase_error_sum {
                // we drift away in one direction, the meanBeatLength is not optimal.
                break;
            }
            i += 1;
        }
        if i > right_index {
            // Verify that the first an the last beat are not correction beats in the same direction
            // This would bend meanBeatLength unfavorably away from the optimum.
            let mut region_border_error = 0.0;
            if right_index > left_index + 2 {
                let first_beat_length = coarse_beats[left_index + 1] - coarse_beats[left_index];
                let last_beat_length = coarse_beats[right_index] - coarse_beats[right_index - 1];
                region_border_error =
                    (first_beat_length + last_beat_length - (2.0 * mean_beat_length)).abs();
            }
            if region_border_error < max_phase_error / 2.0 {
                // We have found a constant enough region.
                let first_beat = coarse_beats[left_index];
                // store the regions for the later stages
                constant_regions.push(ConstRegion {
                    first_beat,
                    beat_length: mean_beat_length,
                });
                // continue with the next region.
                left_index = right_index;
                right_index = coarse_beats.len() - 1;
                continue;
            }
        }
        // Try a by one beat smaller region
        right_index -= 1;
    }

    // Add a final region with zero length to mark the end.
    constant_regions.push(ConstRegion {
        first_beat: coarse_beats[coarse_beats.len() - 1],
        beat_length: 0.0,
    });
    constant_regions
}

/// `BeatUtils::makeConstBpm`. `first_beat` receives the grid anchor.
#[must_use]
pub fn make_const_bpm(
    constant_regions: &[ConstRegion],
    first_beat: Option<&mut f64>,
) -> Option<f64> {
    if constant_regions.is_empty() {
        return None;
    }
    // We assume here the track was recorded with an unhear-able static metronome.
    // This metronome is likely at a full BPM.
    // The track may has intros, outros and bridges without detectable beats.
    // In these regions the detected beat might is floating around and is just wrong.
    // The track may also has regions with different rhythm giving instruments. They
    // have a different shape of onsets and introduce a static beat offset.
    // The track may also have break beats or other issues that makes the detector
    // hook onto a beat that is by an integer fraction off the original metronome.

    // This code aims to find the static metronome and a phase offset.

    // Find the longest region somewhere in the middle of the track to start with.
    // At least this region will be have finally correct annotated beats.

    let mut mid_region_index = 0;
    let mut longest_region_length = 0.0;
    let mut longest_region_beat_length = 0.0;
    for i in 0..constant_regions.len() - 1 {
        let length = constant_regions[i + 1].first_beat - constant_regions[i].first_beat;
        if length > longest_region_length {
            longest_region_length = length;
            longest_region_beat_length = constant_regions[i].beat_length;
            mid_region_index = i;
        }
    }

    if longest_region_length == 0.0 {
        // Could not infer a tempo
        return None;
    }

    let mut longest_region_number_of_beats =
        ((longest_region_length / longest_region_beat_length) + 0.5) as i64;
    let mut longest_region_beat_length_min =
        longest_region_beat_length - (MAX_SECS_PHASE_ERROR / longest_region_number_of_beats as f64);
    let mut longest_region_beat_length_max =
        longest_region_beat_length + (MAX_SECS_PHASE_ERROR / longest_region_number_of_beats as f64);

    let mut start_region_index = mid_region_index;

    // Find a region at the beginning of the track with a similar tempo and phase
    for i in 0..mid_region_index {
        let length = constant_regions[i + 1].first_beat - constant_regions[i].first_beat;
        let number_of_beats = ((length / constant_regions[i].beat_length) + 0.5) as i64;
        if number_of_beats < MIN_REGION_BEAT_COUNT {
            // Request short regions, too unstable.
            continue;
        }
        let this_region_beat_length_min =
            constant_regions[i].beat_length - (MAX_SECS_PHASE_ERROR / number_of_beats as f64);
        let this_region_beat_length_max =
            constant_regions[i].beat_length + (MAX_SECS_PHASE_ERROR / number_of_beats as f64);
        // check if the tempo of the longest region is part of the rounding range of this region
        if longest_region_beat_length > this_region_beat_length_min
            && longest_region_beat_length < this_region_beat_length_max
        {
            // Now check if both regions are at the same phase.
            let new_longest_region_length =
                constant_regions[mid_region_index + 1].first_beat - constant_regions[i].first_beat;

            let beat_length_min = longest_region_beat_length_min.max(this_region_beat_length_min);
            let beat_length_max = longest_region_beat_length_max.min(this_region_beat_length_max);

            let max_number_of_beats = (new_longest_region_length / beat_length_min).round() as i64;
            let min_number_of_beats = (new_longest_region_length / beat_length_max).round() as i64;

            if min_number_of_beats != max_number_of_beats {
                // Ambiguous number of beats, find a closer region.
                continue;
            }
            let number_of_beats = min_number_of_beats;
            let new_beat_length = new_longest_region_length / number_of_beats as f64;
            if new_beat_length > longest_region_beat_length_min
                && new_beat_length < longest_region_beat_length_max
            {
                // Mixxx also stores `newLongestRegionLength` here; nothing reads it.
                longest_region_beat_length = new_beat_length;
                longest_region_number_of_beats = number_of_beats;
                longest_region_beat_length_min = longest_region_beat_length
                    - (MAX_SECS_PHASE_ERROR / longest_region_number_of_beats as f64);
                longest_region_beat_length_max = longest_region_beat_length
                    + (MAX_SECS_PHASE_ERROR / longest_region_number_of_beats as f64);
                start_region_index = i;
                break;
            }
        }
    }

    // Find a region at the end of the track with similar tempo and phase
    for i in (mid_region_index + 1..constant_regions.len() - 1).rev() {
        let length = constant_regions[i + 1].first_beat - constant_regions[i].first_beat;
        let number_of_beats = ((length / constant_regions[i].beat_length) + 0.5) as i64;
        if number_of_beats < MIN_REGION_BEAT_COUNT {
            continue;
        }
        let this_region_beat_length_min =
            constant_regions[i].beat_length - (MAX_SECS_PHASE_ERROR / number_of_beats as f64);
        let this_region_beat_length_max =
            constant_regions[i].beat_length + (MAX_SECS_PHASE_ERROR / number_of_beats as f64);
        if longest_region_beat_length > this_region_beat_length_min
            && longest_region_beat_length < this_region_beat_length_max
        {
            // Now check if both regions are at the same phase.
            let new_longest_region_length = constant_regions[i + 1].first_beat
                - constant_regions[start_region_index].first_beat;

            let min_beat_length = longest_region_beat_length_min.max(this_region_beat_length_min);
            let max_beat_length = longest_region_beat_length_max.min(this_region_beat_length_max);

            let max_number_of_beats = (new_longest_region_length / min_beat_length).round() as i64;
            let min_number_of_beats = (new_longest_region_length / max_beat_length).round() as i64;

            if min_number_of_beats != max_number_of_beats {
                // Ambiguous number of beats, find a closer region.
                continue;
            }
            let number_of_beats = min_number_of_beats;
            let new_beat_length = new_longest_region_length / number_of_beats as f64;
            if new_beat_length > longest_region_beat_length_min
                && new_beat_length < longest_region_beat_length_max
            {
                // Mixxx also stores `newLongestRegionLength` here; nothing reads it.
                longest_region_beat_length = new_beat_length;
                longest_region_number_of_beats = number_of_beats;
                break;
            }
        }
    }

    longest_region_beat_length_min =
        longest_region_beat_length - (MAX_SECS_PHASE_ERROR / longest_region_number_of_beats as f64);
    longest_region_beat_length_max =
        longest_region_beat_length + (MAX_SECS_PHASE_ERROR / longest_region_number_of_beats as f64);

    // Create a const region region form the first beat of the first region to the last beat of the last region.

    let min_round_bpm = 60.0 / longest_region_beat_length_max;
    let max_round_bpm = 60.0 / longest_region_beat_length_min;
    let center_bpm = 60.0 / longest_region_beat_length;

    let round_bpm = valid(round_bpm_within_range(
        min_round_bpm,
        center_bpm,
        max_round_bpm,
    ))?;

    if let Some(first_beat) = first_beat {
        // Move the first beat as close to the start of the track as we can. This is
        // a constant beatgrid so "first beat" only affects the anchor point where
        // bpm adjustments are made.
        // This is a temporary fix, ideally the anchor point for the BPM grid should
        // be the first proper downbeat, or perhaps the CUE point.
        let rounded_beat_length = 60.0 / round_bpm;
        *first_beat = constant_regions[start_region_index].first_beat % rounded_beat_length;
    }
    Some(round_bpm)
}

/// `BeatUtils::trySnap`.
#[must_use]
pub fn try_snap(min_bpm: f64, center_bpm: f64, max_bpm: f64, fraction: f64) -> Option<f64> {
    let snap_bpm = (center_bpm * fraction).round() / fraction;
    (snap_bpm > min_bpm && snap_bpm < max_bpm).then_some(snap_bpm)
}

/// `BeatUtils::roundBpmWithinRange`.
#[must_use]
pub fn round_bpm_within_range(min_bpm: f64, center_bpm: f64, max_bpm: f64) -> f64 {
    // If any BPM is invalid, return the centerBpm as-is to avoid
    // unexpected results in the following calculations
    if valid(min_bpm).is_none() || valid(center_bpm).is_none() || valid(max_bpm).is_none() {
        return center_bpm;
    }

    // First try to snap to a full integer BPM
    if let Some(snap_bpm) = try_snap(min_bpm, center_bpm, max_bpm, 1.0) {
        return snap_bpm;
    }

    // 0.5 BPM are only reasonable if the double value is not insane
    // else other factors below are more typical
    if center_bpm < 85.0 {
        // this can be actually up to 175 BPM
        // allow halve BPM values
        if let Some(snap_bpm) = try_snap(min_bpm, center_bpm, max_bpm, 2.0) {
            return snap_bpm;
        }
    }

    if center_bpm > 127.0 {
        // optimize for 2/3 going down to 85
        // else other factors below are more typical
        if let Some(snap_bpm) = try_snap(min_bpm, center_bpm, max_bpm, 2.0 / 3.0) {
            return snap_bpm;
        }
    }

    // try to snap to a 1/3 Bpm
    // This covers all sorts of 3/2 and 3/4 multipliers
    if let Some(snap_bpm) = try_snap(min_bpm, center_bpm, max_bpm, 3.0) {
        return snap_bpm;
    }

    // try to snap to a 1/12 Bpm
    // This covers all other sorts of typical multipliers
    if let Some(snap_bpm) = try_snap(min_bpm, center_bpm, max_bpm, 12.0) {
        return snap_bpm;
    }

    // else give up and use the original BPM value.
    center_bpm
}

/// `BeatUtils::getBeats`: the beats of every constant region, ironed.
#[must_use]
pub fn get_beats(constant_regions: &[ConstRegion]) -> Vec<f64> {
    let mut beats = Vec::new();
    for i in 0..constant_regions.len().saturating_sub(1) {
        let mut beat = constant_regions[i].first_beat;
        while beat < constant_regions[i + 1].first_beat - BEATS_EPSILON_SECONDS {
            beats.push(beat);
            beat += constant_regions[i].beat_length;
        }
    }
    if let Some(last) = constant_regions.last() {
        beats.push(last.first_beat);
    }
    beats
}

/// `BeatUtils::adjustPhase`. Mixxx asserts that some beat lies within the
/// phase tolerance; without one the anchor is returned unchanged.
#[must_use]
pub fn adjust_phase(first_beat: f64, bpm: f64, beats: &[f64]) -> f64 {
    if valid(bpm).is_none() {
        return first_beat;
    }

    let beat_length = 60.0 / bpm;
    let start_offset = first_beat % beat_length;
    let mut offset_adjust = 0.0;
    let mut offset_adjust_count = 0.0;
    for &beat in beats {
        let mut offset = (beat - start_offset) % beat_length;
        if offset > beat_length / 2.0 {
            offset -= beat_length;
        }
        if offset.abs() < MAX_SECS_PHASE_ERROR {
            offset_adjust += offset;
            offset_adjust_count += 1.0;
        }
    }
    if offset_adjust_count == 0.0 {
        return first_beat;
    }
    offset_adjust /= offset_adjust_count;
    debug_assert!(offset_adjust.abs() < MAX_SECS_PHASE_ERROR);

    first_beat + offset_adjust
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    /// Mixxx `src/test/beatstest.cpp` `BeatsTest.roundBpm`, case for case.
    #[test]
    fn round_bpm() {
        // Integer Bpm
        assert_abs_diff_eq!(
            round_bpm_within_range(121.5, 121.9, 122.4),
            122.0,
            epsilon = 1e-9
        );
        // Half Bpm
        assert_abs_diff_eq!(
            round_bpm_within_range(80.1, 80.4, 80.7),
            80.5,
            epsilon = 1e-9
        );
        // High Half Bpm -> 1/3
        assert_abs_diff_eq!(
            round_bpm_within_range(121.1, 121.4, 122.7),
            121.333_333_333_3,
            epsilon = 1e-9
        );
        // High Half Bpm -> 1/12
        assert_abs_diff_eq!(
            round_bpm_within_range(121.4, 121.46, 122.6),
            121.5,
            epsilon = 1e-9
        );
        // 2/3 Bpm
        assert_abs_diff_eq!(
            round_bpm_within_range(186.276, 186.621, 186.967),
            186.666_666_666,
            epsilon = 1e-8
        );
        // 1/12 Bpm
        assert_abs_diff_eq!(
            round_bpm_within_range(186.01, 186.1, 186.18),
            186.083_333_333_333_3,
            epsilon = 1e-9
        );
    }

    /// Beats on a 512-sample detector step jitter by ±12 ms around a 120 BPM
    /// metronome. The regions iron the jitter away and the BPM is exact.
    #[test]
    fn a_detector_step_jitter_is_ironed_to_the_metronome() {
        let step = 512.0 / 44_100.0;
        let beats = (0..400)
            .map(|i| ((0.3 + f64::from(i) * 0.5) / step).round() * step)
            .collect::<Vec<_>>();
        let regions = retrieve_const_regions(&beats);
        let mut first = 0.0;
        let bpm = make_const_bpm(&regions, Some(&mut first)).unwrap();
        assert_abs_diff_eq!(bpm, 120.0, epsilon = 1e-9);
        let first = adjust_phase(first, bpm, &beats);
        assert!((first - 0.3).abs() < step / 2.0, "{first}");
        assert_abs_diff_eq!(calculate_bpm(&beats).unwrap(), 120.0, epsilon = 1e-9);
    }

    /// A stretch the detector follows half a beat off is its own region; the
    /// regions on both sides join over it because their beat count is unambiguous.
    #[test]
    fn regions_join_across_a_shifted_stretch() {
        let mut beats = (0..300)
            .map(|i| 0.1 + f64::from(i) * 0.5)
            .collect::<Vec<_>>();
        for beat in &mut beats[100..140] {
            *beat += 0.25;
        }
        let regions = retrieve_const_regions(&beats);
        assert!(regions.len() > 3, "{regions:?}");
        let mut first = 0.0;
        let bpm = make_const_bpm(&regions, Some(&mut first)).unwrap();
        assert_abs_diff_eq!(bpm, 120.0, epsilon = 1e-9);
        assert_abs_diff_eq!(adjust_phase(first, bpm, &beats), 0.1, epsilon = 1e-9);
    }

    #[test]
    fn get_beats_expands_each_region_up_to_the_next() {
        let regions = [
            ConstRegion {
                first_beat: 1.0,
                beat_length: 0.5,
            },
            ConstRegion {
                first_beat: 3.0,
                beat_length: 0.4,
            },
            ConstRegion {
                first_beat: 4.2,
                beat_length: 0.0,
            },
        ];
        let beats = get_beats(&regions);
        let expected = [1.0, 1.5, 2.0, 2.5, 3.0, 3.4, 3.8, 4.2];
        assert_eq!(beats.len(), expected.len(), "{beats:?}");
        for (got, want) in beats.iter().zip(expected) {
            assert_abs_diff_eq!(*got, want, epsilon = 1e-9);
        }
    }

    #[test]
    fn too_few_beats_have_no_regions_or_tempo() {
        assert!(retrieve_const_regions(&[1.0]).is_empty());
        assert_eq!(make_const_bpm(&[], None), None);
        assert_eq!(calculate_bpm(&[1.0]), None);
        assert_abs_diff_eq!(
            calculate_bpm(&[0.0, 0.5, 1.0]).unwrap(),
            120.0,
            epsilon = 1e-9
        );
    }
}
