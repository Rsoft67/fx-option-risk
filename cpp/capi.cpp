// Plain C interface, called from Python with ctypes.
#include "engine.hpp"

#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

namespace {
fx::Book make_book(int n_assets, const double* linear, int n_options, const int* asset, const int* call,
                   const double* notional, const double* moneyness, const double* t, const double* vol) {
    fx::Book b;
    b.linear.assign(linear, linear + n_assets);
    for (int i = 0; i < n_options; ++i)
        b.options.push_back({asset[i], call[i] != 0, notional[i], moneyness[i], t[i], vol[i]});
    return b;
}
}  // namespace

API double fx_option_price(int call, double s, double k, double t, double vol, double rd, double rf) {
    return fx::option_price(call != 0, s, k, t, vol, rd, rf);
}

API void fx_revalue(int n_assets, const double* linear, int n_options, const int* asset, const int* call,
                    const double* notional, const double* moneyness, const double* t, const double* vol,
                    const double* returns, long long n, double dt, double* pnl) {
    fx::revalue(make_book(n_assets, linear, n_options, asset, call, notional, moneyness, t, vol), returns,
                static_cast<std::size_t>(n), dt, pnl);
}

API void fx_simulate(int n_assets, const double* linear, int n_options, const int* asset, const int* call,
                     const double* notional, const double* moneyness, const double* t, const double* vol,
                     const double* chol, double df, long long n, unsigned long long seed, double dt, int threads,
                     double* pnl) {
    fx::simulate(make_book(n_assets, linear, n_options, asset, call, notional, moneyness, t, vol), chol, df,
                 static_cast<std::size_t>(n), seed, dt, threads, pnl);
}

API void fx_tail_risk(double* pnl, long long n, double var_level, double es_level, double* var, double* es) {
    fx::tail_risk(pnl, static_cast<std::size_t>(n), var_level, es_level, var, es);
}
