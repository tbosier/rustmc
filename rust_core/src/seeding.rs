//! Deterministic stream separation for seeded RNGs.
//!
//! Eight modules each carried a private copy of this function, seven named
//! `chain_seed` and one `seed_for`. Six were byte-identical; `hurdle`'s combined
//! its arguments with XOR rather than addition, so one primitive had two
//! behaviours and no test compared them. This is the single definition.

/// Derive a stable, well-separated RNG seed for one chain of one stage.
///
/// `domain` keeps distinct stages (fitting, forecasting, posterior prediction)
/// on disjoint streams when a caller reuses one seed across them, which is the
/// common case because the stages share a default seed.
///
/// The three inputs enter in separate SplitMix64 finalizer rounds: the seed is
/// mixed, the domain is folded into the mixed value and mixed again, and the
/// chain's golden-ratio offset is added to that and mixed once more. Each
/// round is a bijection, so distinct chains of one seed and domain never share
/// a stream. The previous form added all three before a single round, so
/// chain `c` of seed `s` was chain 0 of seed `s + c * 0x9E37_79B9_7F4A_7C15`,
/// and two domains met at seeds offset by their difference; mixing each input
/// before the next is combined leaves no such offset. Different seeds can
/// still share a chain: for a fixed chain index and domain the map from seed
/// to stream is a bijection onto all of `u64`, so chain `c > 0` of a seed is
/// chain 0 of exactly one other seed (chain 1 of seed 14758518203450600995 is
/// chain 0 of seed 42), found only by inverting the mixing rounds rather than
/// by any simple relation between the seeds.
pub fn chain_seed(seed: u64, chain_index: usize, domain: u64) -> u64 {
    let keyed = splitmix64_finalize(splitmix64_finalize(seed) ^ domain);
    splitmix64_finalize(keyed.wrapping_add((chain_index as u64).wrapping_mul(GOLDEN_GAMMA)))
}

/// SplitMix64's increment, the odd integer nearest `2^64 / phi`.
const GOLDEN_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// The SplitMix64 output function: a bijection on `u64` that spreads nearby
/// inputs across the whole range.
fn splitmix64_finalize(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

/// Domain separator for the chains of an HMC/NUTS fit through `sampler`,
/// `"SMPL_FIT"`.
pub const SAMPLER_FIT_SEED_DOMAIN: u64 = 0x534D_504C_5F46_4954;

/// Domain separator for the random starting points of those chains,
/// `"SMPLINIT"`.
pub const SAMPLER_INIT_SEED_DOMAIN: u64 = 0x534D_504C_494E_4954;

/// Domain separator for the posterior-predictive stream, `"PRED_GEN"`.
pub const POSTERIOR_PREDICT_SEED_DOMAIN: u64 = 0x5052_4544_5F47_454E;

/// Domain separator for a prior-predictive stream, `"PRIOR_GN"`.
pub const PRIOR_PREDICT_SEED_DOMAIN: u64 = 0x5052_494F_525F_474E;

/// Domain separator for the random starting points of Pathfinder's paths,
/// `"PF_INIT_"`.
pub const PATHFINDER_INIT_SEED_DOMAIN: u64 = 0x5046_5F49_4E49_545F;

/// Domain separator for the draws each Pathfinder path makes (its ELBO
/// estimates and returned draws), `"PF_PATHS"`.
pub const PATHFINDER_PATH_SEED_DOMAIN: u64 = 0x5046_5F50_4154_4853;

/// Domain separator for multi-path Pathfinder's importance resampling,
/// `"PF_PSIS_"`.
pub const PATHFINDER_RESAMPLE_SEED_DOMAIN: u64 = 0x5046_5F50_5349_535F;
/// Domain separator for the seed a fit forecasts with when the caller passes
/// none, `"FCST_DFT"`.
pub const DEFAULT_FORECAST_SEED_DOMAIN: u64 = 0x4643_5354_5F44_4654;

/// The seed a fitted forecasting model forecasts with when the caller passes
/// none, derived from the seed the fit itself was sampled with.
///
/// The Python `forecast` methods of the forecasting fits call this with the
/// fit's own seed; for a batch cell that is the cell's fit seed, which already
/// depends on the batch seed and the cell ID. The forecast then keys each
/// chain's stream from the result exactly as it does from an explicit seed,
/// so omitting the seed is the same as passing this value. The result depends
/// only on `fit_seed`: forecasting one fit twice gives the same draws, and
/// fits with different seeds forecast with different noise, since the map is
/// a bijection.
///
/// The derivation re-keys `fit_seed` through [`DEFAULT_FORECAST_SEED_DOMAIN`]
/// rather than reusing it, so a fit sampled with seed `s` does not, in
/// general, forecast as if the caller had passed `seed=s`, and the value its
/// forecast stage keys chains from has no simple relation to the one its
/// sampler did. The value is fixed across releases; changing it changes every
/// default forecast.
pub fn default_forecast_seed(fit_seed: u64) -> u64 {
    stream_seed(fit_seed, DEFAULT_FORECAST_SEED_DOMAIN)
}

/// Re-key a caller's seed into a named RNG stream.
///
/// A simulation that seeded a generator with the raw integer would replay
/// whichever stream some other stage keyed from that integer — and passing the
/// fit seed is exactly what a caller reaches for. Mixing a domain constant in
/// through the SplitMix64 finalizer separates the streams, the way
/// [`sampler`](crate::sampler) keys its chains through
/// [`SAMPLER_FIT_SEED_DOMAIN`] and the structural, hierarchical, hurdle and
/// dynamic-GLM fits separate their fit, forecast and prior-predictive streams.
/// The finalizer is a bijection, so distinct seeds still give distinct streams
/// within a domain.
///
/// This is [`chain_seed`] for a stage that has only one stream.
pub fn stream_seed(seed: u64, domain: u64) -> u64 {
    chain_seed(seed, 0, domain)
}

/// Key a caller's seed to the observations a fit is about.
///
/// Every fit defaults to one seed, and callers pass one seed for a whole run, so a
/// stream keyed by the seed alone was shared by every series fitted with it. Their
/// posterior draws and forecasts then moved together, up to a correlation of 1, although
/// nothing in the series did: sums over series had intervals far too wide, and
/// differences far too narrow. Series that differ in any value, or in which values are
/// missing, now sample from unrelated streams. Two fits of the same observations at one
/// seed still share a stream.
pub fn data_seed(seed: u64, observations: impl IntoIterator<Item = f64>) -> u64 {
    // Mixing the seed first keeps it from cancelling against the first value: the bits
    // of nearby seeds and nearby numbers differ in the same few places.
    let start = splitmix64_finalize(seed);
    observations.into_iter().fold(start, |key, value| {
        // One bit pattern for every NaN, and for both zeros.
        let bits = if value.is_nan() {
            f64::NAN.to_bits()
        } else {
            (value + 0.0).to_bits()
        };
        splitmix64_finalize(key ^ bits).wrapping_add(GOLDEN_GAMMA)
    })
}

/// Key a caller's seed to the posterior a forecast or prediction is made from, given the
/// values of the draws [`key_draws`] picks, for the reason [`data_seed`] gives.
///
/// The key does not depend on the future inputs, so two scenarios of one fit draw from
/// one stream. It needs nothing but the draws, so it also serves fits saved before it
/// existed. Values are first rounded to about 11 significant digits, so that a build or
/// platform whose arithmetic differs in the last bits usually forecasts with the same
/// noise.
pub fn posterior_seed(seed: u64, draws: impl IntoIterator<Item = f64>) -> u64 {
    const DROPPED_BITS: u32 = 16;
    data_seed(
        seed,
        draws.into_iter().map(|value| {
            let rounded = value.to_bits().saturating_add(1 << (DROPPED_BITS - 1));
            f64::from_bits(rounded >> DROPPED_BITS << DROPPED_BITS)
        }),
    )
}

/// The draws of a chain that identify it in [`posterior_seed`]: up to eight, spread
/// evenly. One would not do, because a draw can saturate: two unrelated probabilities
/// may both round to 1.
pub(crate) fn key_draws<T>(chain: &[T]) -> impl Iterator<Item = &T> {
    chain.iter().step_by(chain.len().div_ceil(8).max(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn data_seeds_separate_series_and_ignore_only_the_kind_of_nan_and_zero() {
        let base = [1.0, 2.0, f64::NAN, 0.0];
        let key = |values: &[f64]| data_seed(42, values.iter().copied());
        assert_eq!(key(&base), key(&[1.0, 2.0, -f64::NAN, -0.0]));
        let others: [&[f64]; 7] = [
            &[1.0, 2.0, f64::NAN],
            &[1.0, 2.0, f64::NAN, 0.0, 0.0],
            &[2.0, 1.0, f64::NAN, 0.0],
            &[1.0, 2.0, 0.0, f64::NAN],
            &[1.0, 2.0f64.next_up(), f64::NAN, 0.0],
            &[-1.0, 2.0, f64::NAN, 0.0],
            &[],
        ];
        let mut keys: Vec<u64> = others.iter().map(|values| key(values)).collect();
        keys.push(key(&base));
        keys.push(data_seed(43, base));
        // Seeds and values one bit apart must not cancel.
        for (seed, value) in [(42, 1.0f64), (43, 1.0f64.next_up())] {
            keys.push(data_seed(seed, [value, 2.0]));
        }
        let count = keys.len();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), count);
    }

    #[test]
    fn posterior_seeds_ignore_the_last_bits_and_see_a_change_of_one_in_ten_billion() {
        let key = |value: f64| posterior_seed(42, [0.3, value]);
        for value in [1.7, -1.7, 1e9 + 0.1, 3e-200] {
            assert_eq!(
                key(value),
                key(value * (1.0 + 4.0 * f64::EPSILON)),
                "{value}"
            );
            assert_ne!(key(value), key(value * (1.0 + 1e-10)), "{value}");
        }
        assert_ne!(
            posterior_seed(42, [0.3, 1.7]),
            posterior_seed(42, [1.7, 0.3])
        );
        assert_ne!(posterior_seed(42, [0.3]), posterior_seed(43, [0.3]));
        // The largest values round up to infinity rather than wrap around.
        assert_eq!(key(f64::MAX), key(f64::INFINITY));
        assert_eq!(key(f64::NAN), key(-f64::NAN));
    }

    #[test]
    fn domains_separate_streams_for_one_seed() {
        assert_ne!(
            chain_seed(42, 0, 0),
            chain_seed(42, 0, POSTERIOR_PREDICT_SEED_DOMAIN)
        );
    }

    #[test]
    fn chains_separate_within_one_domain() {
        let seeds: Vec<u64> = (0..8).map(|c| chain_seed(42, c, 0)).collect();
        let mut unique = seeds.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), seeds.len());
    }

    #[test]
    fn predictive_stream_avoids_every_default_fit_chain() {
        let predictive = chain_seed(42, 0, POSTERIOR_PREDICT_SEED_DOMAIN);
        for chain in 0..64 {
            assert_ne!(predictive, chain_seed(42, chain, SAMPLER_FIT_SEED_DOMAIN));
            assert_ne!(predictive, chain_seed(42, chain, SAMPLER_INIT_SEED_DOMAIN));
        }
    }

    #[test]
    fn pathfinder_streams_avoid_the_sampler_chains_on_the_same_seed() {
        // `init="pathfinder"` hands Pathfinder the fit's own seed.
        // Paths and chains are keyed per index; the resampling is one stream.
        let mut seeds = vec![stream_seed(42, PATHFINDER_RESAMPLE_SEED_DOMAIN)];
        for index in 0..64 {
            seeds.push(chain_seed(42, index, PATHFINDER_INIT_SEED_DOMAIN));
            seeds.push(chain_seed(42, index, PATHFINDER_PATH_SEED_DOMAIN));
            seeds.push(chain_seed(42, index, SAMPLER_FIT_SEED_DOMAIN));
            seeds.push(chain_seed(42, index, SAMPLER_INIT_SEED_DOMAIN));
        }
        let mut unique = seeds.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), seeds.len());
    }

    #[test]
    fn adjacent_fit_seeds_do_not_share_chains() {
        // `seed + chain` made seed 42's chain 1 the same stream as seed 43's
        // chain 0.
        for seed in [0u64, 42, u64::MAX] {
            for chain in 0..16 {
                for other in 0..16 {
                    assert_ne!(
                        chain_seed(seed, chain + 1, SAMPLER_FIT_SEED_DOMAIN),
                        chain_seed(seed.wrapping_add(1), other, SAMPLER_FIT_SEED_DOMAIN)
                    );
                }
            }
        }
    }

    #[test]
    fn some_other_seed_always_shares_a_chain() {
        // The documented counterexample: seeds are not a partition of streams.
        assert_eq!(
            chain_seed(14758518203450600995, 1, SAMPLER_FIT_SEED_DOMAIN),
            chain_seed(42, 0, SAMPLER_FIT_SEED_DOMAIN)
        );
    }

    #[test]
    fn no_seed_offset_reproduces_another_chain_or_domain() {
        // Under the additive form each of these pairs was the same stream.
        for seed in [0u64, 1, 42, 1 << 40, u64::MAX] {
            for chain in 1..64usize {
                let offset = (chain as u64).wrapping_mul(GOLDEN_GAMMA);
                assert_ne!(
                    chain_seed(seed, chain, SAMPLER_FIT_SEED_DOMAIN),
                    chain_seed(seed.wrapping_add(offset), 0, SAMPLER_FIT_SEED_DOMAIN)
                );
            }
            let shift = POSTERIOR_PREDICT_SEED_DOMAIN.wrapping_sub(PRIOR_PREDICT_SEED_DOMAIN);
            assert_ne!(
                chain_seed(seed.wrapping_add(shift), 0, PRIOR_PREDICT_SEED_DOMAIN),
                chain_seed(seed, 0, POSTERIOR_PREDICT_SEED_DOMAIN)
            );
            let flip = POSTERIOR_PREDICT_SEED_DOMAIN ^ PRIOR_PREDICT_SEED_DOMAIN;
            assert_ne!(
                chain_seed(seed ^ flip, 0, PRIOR_PREDICT_SEED_DOMAIN),
                chain_seed(seed, 0, POSTERIOR_PREDICT_SEED_DOMAIN)
            );
        }
    }

    #[test]
    fn default_forecast_seeds_are_pinned() {
        // Changing any of these changes every forecast made without a seed.
        assert_eq!(default_forecast_seed(0), 5_104_780_509_395_384_171);
        assert_eq!(default_forecast_seed(42), 9_390_686_585_675_945_555);
        assert_eq!(default_forecast_seed(43), 6_914_459_892_149_846_973);
        assert_eq!(default_forecast_seed(u64::MAX), 6_034_603_603_240_967_907);
    }

    #[test]
    fn default_forecast_seed_is_neither_the_fit_seed_nor_a_sampler_stream() {
        for seed in [0u64, 1, 42, 43, 1 << 40, u64::MAX] {
            let forecast = default_forecast_seed(seed);
            assert_ne!(forecast, seed);
            assert_ne!(forecast, default_forecast_seed(seed.wrapping_add(1)));
            for chain in 0..64 {
                for domain in [
                    SAMPLER_FIT_SEED_DOMAIN,
                    SAMPLER_INIT_SEED_DOMAIN,
                    POSTERIOR_PREDICT_SEED_DOMAIN,
                    PRIOR_PREDICT_SEED_DOMAIN,
                ] {
                    assert_ne!(forecast, chain_seed(seed, chain, domain));
                    // The forecast keys its chains from the derived seed; none
                    // of those keys is a key the fit drew from.
                    assert_ne!(
                        chain_seed(forecast, chain, POSTERIOR_PREDICT_SEED_DOMAIN),
                        chain_seed(seed, chain, domain)
                    );
                }
            }
        }
    }

    #[test]
    fn nearby_seeds_do_not_produce_nearby_streams() {
        let a = chain_seed(1, 0, 0);
        let b = chain_seed(2, 0, 0);
        assert!(a.abs_diff(b) > 1 << 32, "{a} and {b} are too close");
    }
}
