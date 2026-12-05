use super::*;

fn meter() -> Option<MeterResult> {
    Some(MeterResult {
        meter: 4,
        raw_meter: 4,
        phase: 0,
    })
}

fn fixture(json: &str) -> (Vec<f64>, Vec<f64>, serde_json::Value) {
    let fixture: serde_json::Value = serde_json::from_str(json).unwrap();
    let beats = serde_json::from_value(fixture["beats"].clone()).unwrap();
    let down = serde_json::from_value(fixture["downbeats"].clone()).unwrap();
    (beats, down, fixture)
}

/// Distance of a beat from the nearest node of a one-segment grid.
fn residual(segment: &ferment_engine_core::BeatLatticeSegment, beat: f64) -> f64 {
    let period = 60. / segment.bpm;
    ((beat - segment.first + period / 2.).rem_euclid(period) - period / 2.).abs()
}

#[test]
fn real_dbn_breakdowns_do_not_create_spurious_tempo_excursions() {
    let (beats, down, fixture) = fixture(include_str!("../testdata/dbn-weak-breakdowns.json"));
    let support: Vec<bool> = serde_json::from_value(fixture["support"].clone()).unwrap();
    let duration = 517.9067;
    let q = quantize_beats(&beats, &down, meter(), Some(duration));
    assert_eq!(q.segments.len(), 1, "{:?}", q.segments);
    assert!((q.bpm.unwrap() - 121.).abs() < 0.03, "{:?}", q.bpm);
    let segment = &q.segments[0];
    let mut residuals = beats
        .iter()
        .zip(&support)
        .filter(|(_, s)| **s)
        .map(|(t, _)| residual(segment, *t))
        .collect::<Vec<_>>();
    residuals.sort_by(f64::total_cmp);
    let p90 = residuals[residuals.len() * 9 / 10];
    assert!(p90 < 0.035, "p90={p90}");
    let last = q.beats[q.beats.len() - 1];
    assert!(
        (last - beats[beats.len() - 1]).abs() <= 30. / segment.bpm,
        "the grid ends with the detected beats"
    );
}

/// The decoder followed a kickless breakdown half a beat off. The rest of the
/// track stays on one grid, the BPM is the whole number of the metronome and
/// the anchor sits on the kicks of the first bar.
#[test]
fn an_offbeat_breakdown_keeps_the_whole_track_on_one_grid() {
    let (beats, down, fixture) = fixture(include_str!("../testdata/dbn-offbeat-breakdown.json"));
    let duration = fixture["duration_seconds"].as_f64().unwrap();
    let q = quantize_beats(&beats, &down, meter(), Some(duration));
    assert_eq!(q.segments.len(), 1, "{:?}", q.segments);
    let segment = &q.segments[0];
    assert_eq!(segment.bpm, 124.0);
    assert!((segment.first - 0.03).abs() < 0.015, "{segment:?}");
    let on_grid = beats
        .iter()
        .filter(|t| residual(segment, **t) < 0.025)
        .count();
    assert!(
        on_grid >= 700,
        "{on_grid} of {} beats on the grid",
        beats.len()
    );
    // The shifted breakdown (59-97 s) is the only stretch off the grid.
    assert!(
        beats
            .iter()
            .filter(|t| !(59.0..98.0).contains(*t))
            .all(|t| residual(segment, *t) < 0.025)
    );
    assert_eq!(segment.downbeat_phase, Some(0));
}

#[test]
fn a_wandering_decoded_bar_does_not_become_a_tempo_change_or_shrink_the_song() {
    let mut beats = (0..128).map(|i| 0.2 + i as f64 * 0.5).collect::<Vec<_>>();
    let down = beats.iter().step_by(4).copied().collect::<Vec<_>>();
    // A weak decoded path wanders for a bar, then returns to measured beats.
    for (i, beat) in beats.iter_mut().enumerate().take(39).skip(32) {
        *beat += (i - 31) as f64 * 0.035;
    }
    let q = quantize_beats(&beats, &down, meter(), Some(64.));
    assert_eq!(q.segments.len(), 1, "{:?}", q.segments);
    assert!((q.bpm.unwrap() - 120.).abs() < 1e-8);
    assert_eq!(q.beats.len(), 128, "the wandering bar is not deleted time");
    for (i, &beat) in q.beats.iter().enumerate() {
        assert!((beat - (0.2 + i as f64 * 0.5)).abs() < 1e-8);
    }
}

#[test]
fn too_few_beats_never_invent_a_grid() {
    assert!(
        quantize_beats(&[0.5, 1.0, 1.5], &[], meter(), None)
            .segments
            .is_empty()
    );
    assert!(quantize_beats(&[], &[], meter(), None).segments.is_empty());
}
