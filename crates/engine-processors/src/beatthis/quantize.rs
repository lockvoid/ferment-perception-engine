//! Beat-grid quantization: the detected beats become one constant grid the
//! way Mixxx builds it (`BeatFactory::makePreferredBeats` with its default
//! constant-tempo assumption, `beat_utils`): constant regions of the beats,
//! the longest one extended over neighbours with an unambiguous beat count,
//! a rounded BPM and a phase averaged over the beats on the grid. The
//! downbeat phase is voted by the raw downbeats.

use ferment_engine_core::BeatLatticeSegment;

use super::beat_utils;
use super::meter::MeterResult;
#[cfg(test)]
mod breakdown_tests;

#[cfg(test)]
#[test]
fn bounded_lattice_rejects_expansion_before_allocation_and_preserves_normal_results() {
    let beats = (0..32).map(|n| n as f64 * 0.5).collect::<Vec<_>>();
    assert!(quantize_bounded(&beats, &[], None, None, 16).is_err());
    let actual = quantize_bounded(&beats, &[], None, None, 64).unwrap();
    let expected = quantize_beats(&beats, &[], None, None);
    assert_eq!(actual.beats, expected.beats);
    assert_eq!(actual.segments, expected.segments);
}

#[derive(Debug, Clone)]
pub struct QuantizationResult {
    pub beats: Vec<f64>,
    pub downbeats: Vec<f64>,
    /// The grid tempo — the single number a consumer shows.
    pub bpm: Option<f64>,
    /// The grid as one constant-tempo segment. The flattened
    /// `beats`/`downbeats` above are its expansion.
    pub segments: Vec<BeatLatticeSegment>,
}

impl QuantizationResult {
    fn empty() -> Self {
        Self {
            beats: Vec::new(),
            downbeats: Vec::new(),
            bpm: None,
            segments: Vec::new(),
        }
    }
}

pub fn local_tempo_bpm(beats: &[f64], window_radius: usize) -> Vec<f64> {
    if beats.len() < 3 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(beats.len());
    let last = beats.len() - 1;
    for i in 0..beats.len() {
        let lo = i.saturating_sub(window_radius);
        let hi = (i + window_radius).min(last);
        let interval_count = hi - lo;
        if interval_count < 2 {
            continue;
        }
        let span = beats[hi] - beats[lo];
        if span <= 0.0 {
            continue;
        }
        let local_ibi = span / interval_count as f64;
        if local_ibi > 0.0 {
            out.push(60.0 / local_ibi);
        }
    }
    out
}

pub fn quantize_beats(
    beats: &[f64],
    raw_downbeats: &[f64],
    meter: Option<MeterResult>,
    track_duration: Option<f64>,
) -> QuantizationResult {
    quantize_bounded(beats, raw_downbeats, meter, track_duration, usize::MAX)
        .expect("unbounded result")
}

pub(super) fn quantize_bounded(
    beats: &[f64],
    raw_downbeats: &[f64],
    meter: Option<MeterResult>,
    track_duration: Option<f64>,
    max_events: usize,
) -> ferment_engine_core::Result<QuantizationResult> {
    if beats.len() > max_events || raw_downbeats.len() > max_events {
        return Err(ferment_engine_core::EngineError::invalid_config(
            "Beat result quota exceeded",
        ));
    }
    if beats.len() < 4 {
        return Ok(QuantizationResult::empty());
    }

    // Mixxx `BeatFactory::makePreferredBeats`, constant tempo.
    let constant_regions = beat_utils::retrieve_const_regions(beats);
    if constant_regions.is_empty() {
        return Ok(QuantizationResult::empty());
    }
    let mut first_beat = 0.0;
    let Some(bpm) = beat_utils::make_const_bpm(&constant_regions, Some(&mut first_beat)) else {
        return Ok(QuantizationResult::empty());
    };
    let anchor = beat_utils::adjust_phase(first_beat, bpm, beats);
    let period = 60.0 / bpm;

    // Nodes cover the detected beats and half a period around them, inside
    // the track: no beats are invented in silence before or after them.
    let lower = (beats[0] - period / 2.0).max(0.0);
    let upper = track_duration
        .unwrap_or(f64::INFINITY)
        .min(beats[beats.len() - 1] + period / 2.0);
    let min_index = ((lower - anchor) / period - 1e-9).ceil();
    let max_index = ((upper - anchor) / period - 1e-9).floor();
    if min_index.is_nan() || max_index.is_nan() || min_index > max_index {
        return Ok(QuantizationResult::empty());
    }
    if max_index - min_index + 1.0 > max_events as f64 {
        return Err(ferment_engine_core::EngineError::invalid_config(
            "Quantized beat result quota exceeded",
        ));
    }
    let (min_index, max_index) = (min_index as i64, max_index as i64);
    // max(0, ·): a node at zero can land a few ULPs below it in float.
    let node = |index: i64| (anchor + index as f64 * period).max(0.0);
    let grid = (min_index..=max_index).map(node).collect::<Vec<_>>();

    let mut downbeats = Vec::new();
    let mut downbeat_phase = None;
    if let Some(meter) = meter.filter(|meter| meter.meter > 0) {
        // The bar phase most raw downbeats fall on; the meter's own phase
        // decides a tie.
        let mut phase_counts = vec![0usize; meter.meter];
        for &downbeat in raw_downbeats {
            if downbeat < lower - period / 2.0 || downbeat > upper + period / 2.0 {
                continue;
            }
            let grid_index = ((downbeat - anchor) / period).round() as i64;
            phase_counts[positive_modulo(grid_index, meter.meter as i64) as usize] += 1;
        }
        let fallback_phase = positive_modulo(meter.phase as i64, meter.meter as i64) as usize;
        let mut best_phase = fallback_phase;
        let mut best_count = -1i64;
        for (phase, &count) in phase_counts.iter().enumerate() {
            let count = count as i64;
            if count > best_count || (count == best_count && phase == fallback_phase) {
                best_count = count;
                best_phase = phase;
            }
        }
        downbeats = (min_index..=max_index)
            .filter(|&index| positive_modulo(index - best_phase as i64, meter.meter as i64) == 0)
            .map(node)
            .collect();
        downbeat_phase = downbeats
            .first()
            .map(|first| ((first - grid[0]) / period).round().max(0.0) as usize);
    }

    let segments = vec![BeatLatticeSegment {
        bpm,
        first: grid[0],
        count: grid.len(),
        downbeat_phase,
        meter: meter.map(|meter| meter.meter),
    }];
    Ok(QuantizationResult {
        beats: grid,
        downbeats,
        bpm: Some(bpm),
        segments,
    })
}

pub fn grid_stability(beats: &[f64]) -> f64 {
    if beats.len() < 3 {
        return 0.0;
    }
    let intervals = inter_beat_intervals(beats);
    if intervals.len() < 2 {
        return 0.0;
    }
    let reference_ibi = median(&intervals);
    if reference_ibi <= 0.0 {
        return 0.0;
    }
    let threshold = 0.05;
    let stable = intervals
        .iter()
        .filter(|&&v| (v - reference_ibi).abs() / reference_ibi <= threshold)
        .count();
    stable as f64 / intervals.len() as f64
}

pub fn tempo_stability(beats: &[f64]) -> f64 {
    let local_bpm = local_tempo_bpm(beats, 4);
    if local_bpm.len() < 2 {
        return 0.0;
    }
    let reference = median(&local_bpm);
    if reference <= 0.0 {
        return 0.0;
    }
    let threshold = 0.03;
    let stable = local_bpm
        .iter()
        .filter(|&&b| (b - reference).abs() / reference <= threshold)
        .count();
    stable as f64 / local_bpm.len() as f64
}

pub fn bpm_from_beats(beats: &[f64]) -> Option<f64> {
    let intervals = inter_beat_intervals(beats);
    if intervals.is_empty() {
        return None;
    }
    let m = median(&intervals);
    if m <= 0.0 {
        return None;
    }
    Some(60.0 / m)
}

fn inter_beat_intervals(beats: &[f64]) -> Vec<f64> {
    beats
        .windows(2)
        .filter_map(|w| {
            let d = w[1] - w[0];
            if d > 0.0 { Some(d) } else { None }
        })
        .collect()
}

fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    } else {
        sorted[mid]
    }
}

fn positive_modulo(value: i64, modulus: i64) -> i64 {
    ((value % modulus) + modulus) % modulus
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use serde::Deserialize;

    #[derive(Debug, Deserialize)]
    struct BeatFixture {
        time_signature: String,
        beats: Vec<f64>,
        downbeats: Vec<f64>,
    }

    fn regression_fixture(name: &str) -> BeatFixture {
        let json = match name {
            "j8VwTEV3HD" => include_str!("testdata/j8VwTEV3HD.json"),
            "v8H5hd4SnF" => include_str!("testdata/v8H5hd4SnF.json"),
            "sdOAq0IPSq" => include_str!("testdata/sdOAq0IPSq.json"),
            _ => panic!("unknown BeatQuantizer fixture {name}"),
        };
        serde_json::from_str(json).expect("valid BeatQuantizer fixture")
    }

    fn assert_quantized_downbeats_align_with_raw(name: &str, tolerance: f64) {
        let fixture = regression_fixture(name);
        let meter_n = fixture
            .time_signature
            .split('/')
            .next()
            .and_then(|value| value.parse().ok())
            .unwrap_or(4);
        // Deliberately wrong phase: raw downbeats, rather than this fallback,
        // must establish the actual bar phase.
        let meter = MeterResult {
            meter: meter_n,
            phase: 0,
            raw_meter: meter_n,
        };
        let result = quantize_beats(&fixture.beats, &fixture.downbeats, Some(meter), None);
        assert!(result.beats.len() > 1, "{name}: degenerate grid");
        assert!(
            !result.downbeats.is_empty(),
            "{name}: no quantized downbeats produced"
        );

        let lower = result.beats[0] - tolerance;
        let upper = result.beats[result.beats.len() - 1] + tolerance;
        let in_range = fixture
            .downbeats
            .iter()
            .copied()
            .filter(|value| *value >= lower && *value <= upper)
            .collect::<Vec<_>>();
        assert!(
            in_range.len() >= fixture.downbeats.len().saturating_sub(2),
            "{name}: {} raw downbeats fell outside the quantized grid",
            fixture.downbeats.len() - in_range.len()
        );
        // The bar phase: the grid beat nearest each raw downbeat is a grid
        // downbeat. Single raw beats of these tracks sit up to 65 ms off a
        // grid that holds the majority of them, so timing is checked on the
        // median distance instead.
        for downbeat in in_range {
            let nearest = result
                .beats
                .iter()
                .copied()
                .min_by(|left, right| (left - downbeat).abs().total_cmp(&(right - downbeat).abs()))
                .expect("grid beat");
            assert!(
                result.downbeats.contains(&nearest),
                "{name}: raw downbeat {downbeat}s is nearest the grid beat {nearest}s, not a grid downbeat"
            );
        }
        let mut distances = fixture
            .beats
            .iter()
            .map(|beat| {
                result
                    .beats
                    .iter()
                    .map(|node| (node - beat).abs())
                    .fold(f64::INFINITY, f64::min)
            })
            .collect::<Vec<_>>();
        distances.sort_by(f64::total_cmp);
        let median = distances[distances.len() / 2];
        assert!(median < 0.015, "{name}: median beat distance {median}s");
    }

    #[test]
    fn local_tempo_with_constant_120bpm() {
        let beats: Vec<f64> = (0..16).map(|i| i as f64 * 0.5).collect();
        let bpm = local_tempo_bpm(&beats, 4);
        for v in bpm {
            assert_abs_diff_eq!(v, 120.0, epsilon = 1e-9);
        }
    }

    #[test]
    fn grid_stability_metronomic_is_one() {
        let beats: Vec<f64> = (0..32).map(|i| i as f64 * 0.5).collect();
        assert_abs_diff_eq!(grid_stability(&beats), 1.0, epsilon = 1e-9);
    }

    #[test]
    fn bpm_from_metronomic_120() {
        let beats: Vec<f64> = (0..16).map(|i| i as f64 * 0.5).collect();
        let bpm = bpm_from_beats(&beats).unwrap();
        assert_abs_diff_eq!(bpm, 120.0, epsilon = 1e-9);
    }

    #[test]
    fn quantize_metronomic_produces_clean_grid() {
        // 32 perfect beats every 0.5 s, range 0..15.5 s. One segment; with the
        // half-IBI margin (0.25 s) the emission window is [0, 15.75) and the
        // lattice holds 32 nodes.
        let beats: Vec<f64> = (0..32).map(|i| i as f64 * 0.5).collect();
        let q = quantize_beats(&beats, &[], None, Some(16.0));
        assert_eq!(q.beats.len(), 32);
        assert_abs_diff_eq!(q.bpm.unwrap(), 120.0, epsilon = 1.0);
        assert_eq!(q.segments.len(), 1, "a metronome is one constant tempo");
        assert_eq!(q.segments[0].count, 32);
        assert_abs_diff_eq!(q.segments[0].first, 0.0, epsilon = 1e-6);
        assert_eq!(q.segments[0].meter, None);
        assert_eq!(q.segments[0].downbeat_phase, None);
    }

    /// Mixxx's constant-tempo grid: a sustained tempo change keeps the tempo
    /// and phase of the longest constant region; the other region is not
    /// joined because its tempo is outside the phase tolerance.
    #[test]
    fn a_tempo_change_keeps_the_longest_regions_grid() {
        let mut beats = Vec::with_capacity(300);
        let mut time = 1.0;
        for index in 0..300 {
            beats.push(time + jitter(index, 0.003));
            time += if index < 180 { 0.5 } else { 0.64 };
        }
        let result = quantize_beats(&beats, &[], None, None);
        assert_eq!(result.segments.len(), 1);
        let segment = &result.segments[0];
        assert_abs_diff_eq!(segment.bpm, 120.0, epsilon = 1e-9);
        let grid = &result.beats;
        assert!(grid.windows(2).all(|pair| pair[1] > pair[0]));
        for beat in &beats[..180] {
            let nearest = grid
                .iter()
                .map(|node| (node - beat).abs())
                .fold(f64::INFINITY, f64::min);
            assert!(nearest < 0.01, "beat {beat} is {nearest}s off the grid");
        }
    }

    /// The flattened arrays ARE the segments' concatenated expansion — the
    /// property every consumer of the wire shape relies on.
    #[test]
    fn segments_expand_to_the_flattened_grid() {
        let mut beats = Vec::with_capacity(300);
        let mut time = 1.0;
        for (index, period) in (0..300).map(|i| (i, if i < 150 { 0.5 } else { 0.64 })) {
            beats.push(time + jitter(index, 0.003));
            time += period;
        }
        let downbeats = beats.iter().step_by(4).copied().collect::<Vec<_>>();
        let meter = MeterResult {
            meter: 4,
            phase: 0,
            raw_meter: 4,
        };
        let result = quantize_beats(&beats, &downbeats, Some(meter), None);

        let mut expanded = Vec::new();
        let mut expanded_downbeats = Vec::new();
        for segment in &result.segments {
            let period = 60.0 / segment.bpm;
            for index in 0..segment.count {
                let time = segment.first + index as f64 * period;
                expanded.push(time);
                if let (Some(phase), Some(meter)) = (segment.downbeat_phase, segment.meter)
                    && index >= phase
                    && (index - phase).is_multiple_of(meter)
                {
                    expanded_downbeats.push(time);
                }
            }
        }
        assert_eq!(expanded.len(), result.beats.len());
        for (got, want) in expanded.iter().zip(&result.beats) {
            assert_abs_diff_eq!(got, want, epsilon = 1e-9);
        }
        assert_eq!(expanded_downbeats.len(), result.downbeats.len());
        for (got, want) in expanded_downbeats.iter().zip(&result.downbeats) {
            assert_abs_diff_eq!(got, want, epsilon = 1e-9);
        }
    }

    /// A drum fill that splits one beat is a single outlier inside a constant
    /// region: the grid keeps its tempo.
    #[test]
    fn a_drum_fill_does_not_bend_the_grid() {
        let steady = (0..80).map(|i| f64::from(i) * 0.5).collect::<Vec<_>>();
        let clean = quantize_beats(&steady, &[], None, None);

        // Split beat 40 into a 0.16/0.34 pair — the fill signature.
        let mut with_fill = steady.clone();
        with_fill.insert(41, steady[40] + 0.16);
        let filled = quantize_beats(&with_fill, &[], None, None);

        assert_eq!(filled.segments.len(), 1, "a fill is not a tempo change");
        assert_abs_diff_eq!(filled.segments[0].bpm, clean.segments[0].bpm, epsilon = 0.5);
    }

    #[test]
    fn test_j8_vw_tev3_hd_quantized_downbeats_on_raw_phase() {
        assert_quantized_downbeats_align_with_raw("j8VwTEV3HD", 0.06);

        // Pin the disputed bar: 33.779s is the real downbeat. 33.085s is
        // merely a beat and was the old one-beat-early result.
        let fixture = regression_fixture("j8VwTEV3HD");
        let meter = MeterResult {
            meter: 4,
            phase: 0,
            raw_meter: 4,
        };
        let result = quantize_beats(&fixture.beats, &fixture.downbeats, Some(meter), None);
        let near_33 = result
            .downbeats
            .iter()
            .copied()
            .filter(|value| (33.0..=34.5).contains(value))
            .collect::<Vec<_>>();
        assert!(
            near_33.iter().any(|value| (value - 33.779).abs() < 0.06),
            "expected a downbeat at ~33.779s; got {near_33:?}"
        );
        assert!(
            !near_33.iter().any(|value| (value - 33.085).abs() < 0.06),
            "33.085s is a beat, not a downbeat"
        );
    }

    #[test]
    fn test_v8_h5hd4_sn_f_correct_stays_correct() {
        assert_quantized_downbeats_align_with_raw("v8H5hd4SnF", 0.06);
    }

    #[test]
    fn test_sd_o_aq0_ip_sq_quantized_tempo_matches_median() {
        let fixture = regression_fixture("sdOAq0IPSq");
        let median_bpm = 60.0 / median(&inter_beat_intervals(&fixture.beats));
        let meter = MeterResult {
            meter: 4,
            phase: 0,
            raw_meter: 4,
        };
        let result = quantize_beats(&fixture.beats, &fixture.downbeats, Some(meter), None);
        let bpm = result.bpm.expect("quantized BPM");
        assert_abs_diff_eq!(bpm, median_bpm, epsilon = median_bpm * 0.1);
        assert!(
            bpm < 85.0,
            "must not be the ~98 BPM density latch; bpm={bpm}"
        );
    }

    fn deterministic_unit(index: usize) -> f64 {
        let mut value = (index as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        value ^= value >> 30;
        value = value.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value ^= value >> 27;
        value = value.wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^= value >> 31;
        (value >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn jitter(index: usize, amplitude: f64) -> f64 {
        (deterministic_unit(index) * 2.0 - 1.0) * amplitude
    }

    fn variable_beats(count: usize, center: f64, variation: f64) -> Vec<f64> {
        let mut beats = Vec::with_capacity(count);
        let mut time = 0.0;
        for index in 0..count {
            beats.push(time);
            let jitter = (deterministic_unit(index) * 2.0 - 1.0) * variation;
            time += center * (1.0 + jitter);
        }
        beats
    }

    mod grid_stability_tests {
        use super::*;

        #[test]
        fn test_empty_beats() {
            assert_eq!(grid_stability(&[]), 0.0);
        }

        #[test]
        fn test_single_beat() {
            assert_eq!(grid_stability(&[1.0]), 0.0);
        }

        #[test]
        fn test_two_beats() {
            assert_eq!(grid_stability(&[0.0, 0.5]), 0.0);
        }

        #[test]
        fn test_three_beats_minimum() {
            assert_eq!(grid_stability(&[0.0, 0.5, 1.0]), 1.0);
        }

        #[test]
        fn test_perfect_metronome_120_bpm() {
            let beats = (0..100).map(|index| index as f64 * 0.5).collect::<Vec<_>>();
            assert_eq!(grid_stability(&beats), 1.0);
        }

        #[test]
        fn test_perfect_metronome_60_bpm() {
            let beats = (0..50).map(|index| index as f64).collect::<Vec<_>>();
            assert_eq!(grid_stability(&beats), 1.0);
        }

        #[test]
        fn test_perfect_metronome_180_bpm() {
            let beats = (0..200)
                .map(|index| index as f64 * (60.0 / 180.0))
                .collect::<Vec<_>>();
            assert_eq!(grid_stability(&beats), 1.0);
        }

        #[test]
        fn test_slight_jitter() {
            assert!(grid_stability(&variable_beats(100, 0.5, 0.02)) > 0.9);
        }

        #[test]
        fn test_beat_tracker_typical_error() {
            let mut beats = Vec::new();
            let mut time = 0.0;
            for index in 0..100 {
                beats.push(time);
                time += 0.5 + if index % 2 == 0 { 0.01 } else { -0.01 };
            }
            assert!(grid_stability(&beats) > 0.95);
        }

        #[test]
        fn test_moderate_rubato() {
            let stability = grid_stability(&variable_beats(100, 0.5, 0.08));
            assert!(stability < 0.8, "stability={stability}");
            assert!(stability > 0.2, "stability={stability}");
        }

        #[test]
        fn test_high_rubato() {
            let stability = grid_stability(&variable_beats(100, 0.5, 0.20));
            assert!(stability < 0.5, "stability={stability}");
        }

        #[test]
        fn test_random_intervals() {
            let mut beats = Vec::new();
            let mut time = 0.0;
            for index in 0..50 {
                beats.push(time);
                time += 0.2 + deterministic_unit(index) * 1.3;
            }
            let stability = grid_stability(&beats);
            assert!(stability < 0.3, "stability={stability}");
        }

        #[test]
        fn test_few_outliers_dont_tank_score() {
            let mut beats = (0..100).map(|index| index as f64 * 0.5).collect::<Vec<_>>();
            beats[50] += 0.25;
            beats[75] += 0.3;
            assert!(grid_stability(&beats) > 0.9);
        }

        #[test]
        fn test_tempo_change_middle() {
            let mut beats = Vec::new();
            let mut time = 0.0;
            for _ in 0..50 {
                beats.push(time);
                time += 0.5;
            }
            for _ in 0..50 {
                beats.push(time);
                time += 60.0 / 140.0;
            }
            assert!(grid_stability(&beats) < 0.7);
        }

        #[test]
        fn test_exactly_at_threshold() {
            let beats = (0..100)
                .map(|index| index as f64 * 0.5 * 1.05)
                .collect::<Vec<_>>();
            assert_eq!(grid_stability(&beats), 1.0);
        }

        #[test]
        fn test_just_over_threshold() {
            let mut beats = Vec::new();
            let mut time = 0.0;
            for index in 0..100 {
                beats.push(time);
                time += if index < 50 { 0.5 } else { 0.5 * 1.06 };
            }
            assert_abs_diff_eq!(grid_stability(&beats), 0.5, epsilon = 0.1);
        }
    }

    mod tempo_stability_tests {
        use super::*;

        #[test]
        fn test_empty_beats() {
            assert_eq!(tempo_stability(&[]), 0.0);
        }

        #[test]
        fn test_perfect_metronome_120_bpm() {
            let beats = (0..100).map(|index| index as f64 * 0.5).collect::<Vec<_>>();
            assert_eq!(tempo_stability(&beats), 1.0);
        }

        #[test]
        fn test_small_beat_jitter_preserves_tempo_stability() {
            let mut beats = Vec::new();
            let mut time = 0.0;
            for index in 0..100 {
                beats.push(time);
                time += 0.5 + if index % 2 == 0 { 0.01 } else { -0.01 };
            }
            assert!(tempo_stability(&beats) > 0.95);
        }

        #[test]
        fn test_gradual_tempo_drift_reduces_tempo_stability() {
            let mut beats = Vec::new();
            let mut time = 0.0;
            for index in 0..120 {
                beats.push(time);
                let progress = index as f64 / 119.0;
                time += 0.5 * (1.0 - 0.08 * progress);
            }
            assert!(tempo_stability(&beats) < 0.8);
        }

        #[test]
        fn test_section_tempo_change_reduces_tempo_stability() {
            let mut beats = Vec::new();
            let mut time = 0.0;
            for _ in 0..50 {
                beats.push(time);
                time += 0.5;
            }
            for _ in 0..50 {
                beats.push(time);
                time += 60.0 / 140.0;
            }
            assert!(tempo_stability(&beats) < 0.7);
        }
    }
}
