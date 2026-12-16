#include "engine.hpp"

#include <algorithm>
#include <cmath>
#include <thread>

namespace fx {
namespace {

constexpr double kTwoPi = 6.283185307179586;
constexpr std::size_t kBlock = 1024;  // paths per random stream

// xoshiro256++ seeded with splitmix64. The distributions of <random> differ between standard
// libraries. Written here, they give the same draws everywhere, up to rounding in log and sin.
class Rng {
public:
    explicit Rng(std::uint64_t seed) {
        for (auto& s : state_) {
            seed += 0x9e3779b97f4a7c15ULL;
            std::uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            s = z ^ (z >> 31);
        }
    }
    // Uniform in (0, 1): zero is excluded because its logarithm is taken.
    double uniform() { return (static_cast<double>(next() >> 11) + 0.5) * 0x1.0p-53; }

    double normal() {
        if (has_spare_) {
            has_spare_ = false;
            return spare_;
        }
        const double r = std::sqrt(-2.0 * std::log(uniform()));
        const double a = kTwoPi * uniform();
        spare_ = r * std::sin(a);
        has_spare_ = true;
        return r * std::cos(a);
    }

    // Marsaglia-Tsang, for shape >= 1.
    double gamma(double shape) {
        const double d = shape - 1.0 / 3.0, c = 1.0 / std::sqrt(9.0 * d);
        for (;;) {
            const double x = normal(), b = 1.0 + c * x;
            if (b <= 0.0) continue;
            const double v = b * b * b;
            if (std::log(uniform()) < 0.5 * x * x + d - d * v + d * std::log(v)) return d * v;
        }
    }

private:
    static std::uint64_t rotl(std::uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    std::uint64_t next() {
        const std::uint64_t out = rotl(state_[0] + state_[3], 23) + state_[0], t = state_[1] << 17;
        state_[2] ^= state_[0];
        state_[3] ^= state_[1];
        state_[1] ^= state_[2];
        state_[0] ^= state_[3];
        state_[2] ^= t;
        state_[3] = rotl(state_[3], 45);
        return out;
    }
    std::uint64_t state_[4];
    double spare_ = 0.0;
    bool has_spare_ = false;
};

// Everything that does not change from one scenario to the next is computed once.
// Rates are zero over one day, so the price is spot * N(d1) - strike * N(d2).
struct Prepared {
    const Book& book;
    struct Leg {
        int asset;
        double sign, notional, strike, log_strike, sd, inv_sd, today;
    };
    std::vector<Leg> legs;

    Prepared(const Book& b, double dt) : book(b) {
        for (const Option& o : b.options) {
            const double sd = o.vol * std::sqrt(std::max(o.t - dt, 0.0));
            legs.push_back({o.asset, o.call ? 1.0 : -1.0, o.notional, o.moneyness, std::log(o.moneyness), sd,
                            sd > 0.0 ? 1.0 / sd : 0.0, option_price(o.call, 1.0, o.moneyness, o.t, o.vol, 0.0, 0.0)});
        }
    }

    double pnl(const double* r) const {
        double total = 0.0;
        for (std::size_t a = 0; a < book.linear.size(); ++a) total += book.linear[a] * std::expm1(r[a]);
        for (const Leg& g : legs) {
            const double spot = std::exp(r[g.asset]);
            double price;
            if (g.sd > 0.0) {
                const double d1 = (r[g.asset] - g.log_strike) * g.inv_sd + 0.5 * g.sd;
                price = g.sign * (spot * norm_cdf(g.sign * d1) - g.strike * norm_cdf(g.sign * (d1 - g.sd)));
            } else {
                price = std::max(g.sign * (spot - g.strike), 0.0);
            }
            total += g.notional * (price - g.today);
        }
        return total;
    }
};

}  // namespace

double norm_cdf(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }

double option_price(bool call, double spot, double strike, double t, double vol, double rd, double rf) {
    const double s = spot * std::exp(-rf * std::max(t, 0.0)), k = strike * std::exp(-rd * std::max(t, 0.0));
    const double sd = vol * std::sqrt(std::max(t, 0.0));
    const double sign = call ? 1.0 : -1.0;
    if (sd <= 0.0) return std::max(sign * (s - k), 0.0);
    const double d1 = std::log(s / k) / sd + 0.5 * sd;
    return sign * (s * norm_cdf(sign * d1) - k * norm_cdf(sign * (d1 - sd)));
}

void revalue(const Book& book, const double* returns, std::size_t n, double dt, double* pnl) {
    const Prepared prepared(book, dt);
    const std::size_t m = book.linear.size();
    for (std::size_t i = 0; i < n; ++i) pnl[i] = prepared.pnl(returns + i * m);
}

void simulate(const Book& book, const double* chol, double df, std::size_t n_paths, std::uint64_t seed, double dt,
              int threads, double* pnl) {
    const Prepared prepared(book, dt);
    const std::size_t m = book.linear.size(), blocks = (n_paths + kBlock - 1) / kBlock;
    const std::size_t workers = std::min<std::size_t>(std::max(threads, 1), std::max<std::size_t>(blocks, 1));

    auto work = [&](std::size_t first) {
        std::vector<double> z(m), r(m);
        for (std::size_t b = first; b < blocks; b += workers) {
            Rng rng(seed * 0xd1342543de82ef95ULL + b);  // one stream per block: the threads do not matter
            const std::size_t end = std::min(n_paths, (b + 1) * kBlock);
            for (std::size_t i = b * kBlock; i < end; ++i) {
                for (auto& v : z) v = rng.normal();
                // Student-t = normal / sqrt(chi2 / df), times sqrt((df - 2) / df) to keep the variance.
                const double scale = df > 2.0 ? std::sqrt((df - 2.0) / (2.0 * rng.gamma(0.5 * df))) : 1.0;
                for (std::size_t a = 0; a < m; ++a) {
                    double s = 0.0;
                    for (std::size_t k = 0; k <= a; ++k) s += chol[a * m + k] * z[k];
                    r[a] = scale * s;
                }
                pnl[i] = prepared.pnl(r.data());
            }
        }
    };
    std::vector<std::thread> pool;
    for (std::size_t w = 1; w < workers; ++w) pool.emplace_back(work, w);
    work(0);
    for (auto& t : pool) t.join();
}

void tail_risk(double* pnl, std::size_t n, double var_level, double es_level, double* var, double* es) {
    auto rank = [n](double level) {
        const auto k = static_cast<std::size_t>(std::ceil((1.0 - level) * static_cast<double>(n) - 1e-9));
        return std::min(std::max<std::size_t>(k, 1), n);
    };
    const std::size_t kv = rank(var_level), ke = rank(es_level);
    std::nth_element(pnl, pnl + (kv - 1), pnl + n);
    *var = -pnl[kv - 1];
    std::nth_element(pnl, pnl + (ke - 1), pnl + n);
    double s = 0.0;
    for (std::size_t i = 0; i < ke; ++i) s += pnl[i];
    *es = -s / static_cast<double>(ke);
}

}  // namespace fx
