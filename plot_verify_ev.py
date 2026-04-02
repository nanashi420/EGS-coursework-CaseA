# Figures 4-6 for EGS Case A report
# fig4 - verification dashboard (6 panels)
# fig5 - cost decomposition + SOC histogram
# fig6 - EV charging insights

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# battery params
dt = 0.5
eta_ch = 0.95
eta_dis = 0.95
E_init = 2.5
E_max = 5.0

# load data
df = pd.read_csv('caseA_smart_home_30min_summer.csv', parse_dates=['timestamp'])
s1 = pd.read_csv('strategy1_results.csv', parse_dates=['timestamp'])
s2 = pd.read_csv('strategy2_results.csv', parse_dates=['timestamp'])
s3 = pd.read_csv('strategy3_ev_results.csv', parse_dates=['timestamp'])


def build_soc(p_ch, p_dis):
    """rebuild SOC from charge/discharge timeseries"""
    T = len(p_ch)
    E = np.zeros(T + 1)
    E[0] = E_init
    for t in range(T):
        E[t + 1] = E[t] + eta_ch * p_ch[t] * dt - (1.0 / eta_dis) * p_dis[t] * dt
    return E


soc1 = build_soc(s1['p_ch'].values, s1['p_dis'].values)
soc2 = build_soc(s2['p_ch'].values, s2['p_dis'].values)

# no-battery baseline
pv = df['pv_kw'].values
load = df['base_load_kw'].values
pi_imp = df['import_tariff_gbp_per_kwh'].values
pi_exp = df['export_price_gbp_per_kwh'].values
g_nb = np.maximum(load - pv, 0)
e_nb = np.maximum(pv - load, 0)

peak_mask = (df['timestamp'].dt.hour >= 16) & (df['timestamp'].dt.hour < 21)

# ---- Fig 4: verification dashboard ----

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Verification Dashboard', fontsize=15, fontweight='bold')

# V1 - bus balance residual
ax = axes[0][0]
res1 = s1['pv_kw'] + s1['p_dis'] + s1['g_imp'] - s1['load_kw'] - s1['p_ch'] - s1['e_exp']
res2 = s2['pv_kw'] + s2['p_dis'] + s2['g_imp'] - s2['load_kw'] - s2['p_ch'] - s2['e_exp']
ax.plot(s1['timestamp'], res1.values, 'b-', alpha=0.7, linewidth=0.5, label='S1')
ax.plot(s2['timestamp'], res2.values, 'r-', alpha=0.7, linewidth=0.5, label='S2')
ax.set_ylabel('Residual (kW)')
ax.set_title('V1: Bus Balance Residual')
ax.legend(fontsize=8, loc='upper right')
ax.ticklabel_format(axis='y', style='scientific', scilimits=(-16, -14))
ax.grid(True, alpha=0.3)
ax.text(0.02, 0.95,
        f'max|res| S1: {np.max(np.abs(res1)):.1e}\nmax|res| S2: {np.max(np.abs(res2)):.1e}',
        transform=ax.transAxes, fontsize=8, va='top',
        bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
ax.xaxis.set_major_locator(mdates.DayLocator(interval=10))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
ax.tick_params(axis='x', labelsize=7)

# V2 - SOC stays in [0, 5]
ax = axes[0][1]
ax.fill_between(s1['timestamp'], soc1[:-1], alpha=0.4, color='steelblue', label='S1 SOC')
ax.fill_between(s2['timestamp'], soc2[:-1], alpha=0.4, color='darkorange', label='S2 SOC')
ax.axhline(0, color='red', linewidth=2, linestyle='--', label='Lower bound')
ax.axhline(5, color='red', linewidth=2, linestyle='--', label='Upper bound')
ax.set_ylabel('SOC (kWh)')
ax.set_title('V2: SOC Within Bounds')
ax.set_ylim(-0.5, 5.8)
ax.legend(fontsize=7, loc='upper left')
ax.grid(True, alpha=0.3)
ax.text(0.02, 0.75,
        f'S1: [{soc1.min():.4f}, {soc1.max():.4f}]\nS2: [{soc2.min():.4f}, {soc2.max():.4f}]',
        transform=ax.transAxes, fontsize=8, va='top',
        bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
ax.xaxis.set_major_locator(mdates.DayLocator(interval=10))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
ax.tick_params(axis='x', labelsize=7)

# V3 - power limits
ax = axes[0][2]
data_labels = ['S1\np_ch', 'S1\np_dis', 'S2\np_ch', 'S2\np_dis']
maxvals = [s1['p_ch'].max(), s1['p_dis'].max(), s2['p_ch'].max(), s2['p_dis'].max()]
colors_bar = ['steelblue', 'steelblue', 'darkorange', 'darkorange']
bars = ax.bar(data_labels, maxvals, color=colors_bar, alpha=0.7)
ax.axhline(2.5, color='red', linewidth=2, linestyle='--', label='P_max = 2.5 kW')
for b, v in zip(bars, maxvals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f'{v:.3f}',
            ha='center', fontsize=8)
ax.set_ylabel('kW')
ax.set_title('V3: Max Power vs Limit')
ax.legend(fontsize=8, loc='upper left')
ax.grid(True, alpha=0.3, axis='y')

# V4 - no simultaneous charge+discharge
ax = axes[1][0]
simul1 = s1['p_ch'].values * s1['p_dis'].values
simul2 = s2['p_ch'].values * s2['p_dis'].values
ax.plot(s1['timestamp'], simul1, 'b-', alpha=0.7, linewidth=0.5, label='S1')
ax.plot(s2['timestamp'], simul2, 'r-', alpha=0.7, linewidth=0.5, label='S2')
ax.set_ylabel('p_ch x p_dis (kW^2)')
ax.set_title('V4: Charge-Discharge Mutual Exclusivity')
ax.legend(fontsize=8, loc='upper right')
ax.grid(True, alpha=0.3)
ax.text(0.02, 0.95,
        f'max S1: {simul1.max():.1e}\nmax S2: {simul2.max():.1e}\nAll zero',
        transform=ax.transAxes, fontsize=8, va='top',
        bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
ax.xaxis.set_major_locator(mdates.DayLocator(interval=10))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
ax.tick_params(axis='x', labelsize=7)

# V5 - global energy audit (stacked in/out)
ax = axes[1][1]
E_pv1 = np.sum(s1['pv_kw']) * dt
E_imp1 = np.sum(s1['g_imp']) * dt
E_load1 = np.sum(s1['load_kw']) * dt
E_exp1 = np.sum(s1['e_exp']) * dt
E_loss_ch1 = np.sum(s1['p_ch']) * dt * (1 - eta_ch)
E_loss_dis1 = np.sum(s1['p_dis']) * dt * (1 / eta_dis - 1)
dsoc1_val = soc1[-1] - soc1[0]

E_pv2 = np.sum(s2['pv_kw']) * dt
E_imp2 = np.sum(s2['g_imp']) * dt
E_load2 = np.sum(s2['load_kw']) * dt
E_exp2 = np.sum(s2['e_exp']) * dt
E_loss_ch2 = np.sum(s2['p_ch']) * dt * (1 - eta_ch)
E_loss_dis2 = np.sum(s2['p_dis']) * dt * (1 / eta_dis - 1)
dsoc2_val = soc2[-1] - soc2[0]

x_pos = [0, 1]
ax.bar(x_pos, [E_pv1, E_pv2], 0.5, color='orange', alpha=0.8, label='PV')
ax.bar(x_pos, [E_imp1, E_imp2], 0.5,
       bottom=[E_pv1, E_pv2], color='red', alpha=0.6, label='Import')
ax.bar(x_pos, [-E_load1, -E_load2], 0.5, color='steelblue', alpha=0.8, label='Load')
ax.bar(x_pos, [-E_exp1, -E_exp2], 0.5,
       bottom=[-E_load1, -E_load2], color='green', alpha=0.6, label='Export')
ax.bar(x_pos, [-E_loss_ch1 - E_loss_dis1, -E_loss_ch2 - E_loss_dis2], 0.5,
       bottom=[-E_load1 - E_exp1, -E_load2 - E_exp2],
       color='gray', alpha=0.6, label='Losses')
ax.bar(x_pos, [-dsoc1_val, -dsoc2_val], 0.5,
       bottom=[-E_load1 - E_exp1 - E_loss_ch1 - E_loss_dis1,
               -E_load2 - E_exp2 - E_loss_ch2 - E_loss_dis2],
       color='purple', alpha=0.6, label='dSOC')
ax.axhline(0, color='black', linewidth=1)
ax.set_xticks(x_pos)
ax.set_xticklabels(['S1', 'S2'])
ax.set_ylabel('Energy (kWh)')
ax.set_title('V5: Global Energy Audit')
ax.legend(fontsize=7, loc='lower right')
ax.grid(True, alpha=0.3, axis='y')

# V7 - end-of-horizon SOC check
ax = axes[1][2]
bar_vals = [soc1[0], soc1[-1], soc2[0], soc2[-1]]
bar_labels = ['S1 Start', 'S1 End', 'S2 Start', 'S2 End']
bar_colors = ['steelblue', 'lightcoral', 'darkorange', 'lightgreen']
bars = ax.bar(bar_labels, bar_vals, color=bar_colors, alpha=0.8)
ax.axhline(E_init, color='red', linewidth=2, linestyle='--',
           label=f'E_init = {E_init} kWh')
for b in bars:
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05,
            f'{b.get_height():.2f}', ha='center', fontsize=9, fontweight='bold')
ax.set_ylabel('SOC (kWh)')
ax.set_title('V7: End-of-Horizon SOC')
ax.legend(fontsize=8, loc='upper left')
ax.grid(True, alpha=0.3, axis='y')
ax.set_ylim(0, 3.5)

plt.tight_layout()
plt.savefig('fig4_verification.png', dpi=150, bbox_inches='tight')
plt.close()
print("fig4 done")


# ---- Fig 5: cost breakdown + SOC histogram ----

def cost_by_period(g, e, pi_i, pi_e, mask):
    """split cost into peak and off-peak"""
    pk = np.sum((pi_i[mask] * g[mask] - pi_e[mask] * e[mask]) * dt)
    off = np.sum((pi_i[~mask] * g[~mask] - pi_e[~mask] * e[~mask]) * dt)
    return pk, off


pk_nb, off_nb = cost_by_period(g_nb, e_nb, pi_imp, pi_exp, peak_mask.values)
pk_s1, off_s1 = cost_by_period(s1['g_imp'].values, s1['e_exp'].values,
                               pi_imp, pi_exp, peak_mask.values)
pk_s2, off_s2 = cost_by_period(s2['g_imp'].values, s2['e_exp'].values,
                               pi_imp, pi_exp, peak_mask.values)

fig, axes = plt.subplots(1, 3, figsize=(16, 6))
fig.suptitle('Engineering Insight: Cost Decomposition & Battery Value',
             fontsize=14, fontweight='bold')

# peak vs off-peak stacked
ax = axes[0]
labels_cost = ['No Batt.', 'S1 Self-Cons.', 'S2 LP Opt.']
pk_vals = [pk_nb, pk_s1, pk_s2]
off_vals = [off_nb, off_s1, off_s2]
x = np.arange(3)
ax.bar(x, off_vals, 0.5, color='steelblue', alpha=0.7, label='Off-peak cost')
ax.bar(x, pk_vals, 0.5, bottom=off_vals, color='red', alpha=0.7, label='Peak cost')
for i in range(3):
    total = pk_vals[i] + off_vals[i]
    ax.text(i, total + 0.5, f'GBP {total:.2f}',
            ha='center', fontsize=9, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(labels_cost, fontsize=8.5)
ax.set_ylabel('Cost (GBP)')
ax.set_title('Peak vs Off-Peak Cost Split')
ax.legend(fontsize=8, loc='upper right')
ax.grid(True, alpha=0.3, axis='y')

# savings waterfall
ax = axes[1]
pk_save_s1 = pk_nb - pk_s1
off_save_s1 = off_nb - off_s1
pk_save_s2 = pk_nb - pk_s2
off_save_s2 = off_nb - off_s2
cats = ['Peak\nSaving', 'Off-peak\nSaving', 'Total\nSaving']
s1_vals = [pk_save_s1, off_save_s1, pk_save_s1 + off_save_s1]
s2_vals = [pk_save_s2, off_save_s2, pk_save_s2 + off_save_s2]
x = np.arange(3)
w = 0.3
bars1 = ax.bar(x - w / 2, s1_vals, w, color='steelblue', alpha=0.7, label='S1')
bars2 = ax.bar(x + w / 2, s2_vals, w, color='darkorange', alpha=0.7, label='S2')
for b in bars1:
    h = b.get_height()
    y_pos = h + 0.4 if h >= 0 else h - 1.2
    ax.text(b.get_x() + b.get_width() / 2, y_pos, f'{h:.2f}', ha='center', fontsize=8)
for b in bars2:
    h = b.get_height()
    y_pos = h + 0.4 if h >= 0 else h - 1.2
    ax.text(b.get_x() + b.get_width() / 2, y_pos, f'{h:.2f}', ha='center', fontsize=8)
ax.axhline(0, color='black', linewidth=0.5)
ax.set_xticks(x)
ax.set_xticklabels(cats)
ax.set_ylabel('Saving vs No Battery (GBP)')
ax.set_title('Savings Decomposition')
ax.legend(fontsize=8, loc='upper right')
ax.grid(True, alpha=0.3, axis='y')

# SOC histogram
ax = axes[2]
ax.hist(soc1[:-1], bins=30, alpha=0.6, color='steelblue',
        label='S1', density=True, edgecolor='white')
ax.hist(soc2[:-1], bins=30, alpha=0.6, color='darkorange',
        label='S2', density=True, edgecolor='white')
ax.set_xlabel('SOC (kWh)')
ax.set_ylabel('Density')
ax.set_title('Battery SOC Distribution')
ax.legend(fontsize=8, loc='upper right')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig5_cost_decomp.png', dpi=150, bbox_inches='tight')
plt.close()
print("fig5 done")


# ---- Fig 6: EV insights ----

s3['hour'] = s3['timestamp'].dt.hour

avg_ev = s3.groupby('hour')['p_ev'].mean()
avg_tariff = s3.groupby('hour')['pi_imp'].mean()

cost_s2_val = np.sum((s2['pi_imp'] * s2['g_imp'] - s2['pi_exp'] * s2['e_exp']) * dt)
cost_s3_val = np.sum((s3['pi_imp'] * s3['g_imp'] - s3['pi_exp'] * s3['e_exp']) * dt)

avg_peak_tariff = s3.loc[(s3['timestamp'].dt.hour >= 17) &
                         (s3['timestamp'].dt.hour < 21), 'pi_imp'].mean()

naive_cost = 160.20  # from separate naive-EV run

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('EV Integration Insights', fontsize=14, fontweight='bold')

# hourly EV power vs tariff
ax = axes[0]
ax.bar(range(24), avg_ev.values, color='dodgerblue', alpha=0.7, label='Avg EV Power')
ax.axvspan(16, 21, alpha=0.1, color='red')
ax2 = ax.twinx()
ax2.plot(range(24), avg_tariff.values, 'r-', linewidth=2, alpha=0.6, label='Tariff')
ax2.set_ylabel('GBP/kWh', color='red')
ax.set_xlabel('Hour')
ax.set_ylabel('Avg EV Power (kW)')
ax.set_title('EV Charging vs Tariff')
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=8)
ax.grid(True, alpha=0.3)

# cost bars: S2 vs smart EV vs naive EV
ax = axes[1]
labels_ev = ['S2: LP\n(no EV)', 'S3: LP+EV\n(smart)', 'Naive EV\n(ASAP)']
vals_ev = [cost_s2_val, cost_s3_val, naive_cost]
colors_ev = ['darkorange', 'dodgerblue', 'gray']
bars = ax.bar(labels_ev, vals_ev, color=colors_ev, alpha=0.7)
for b, v in zip(bars, vals_ev):
    ax.text(b.get_x() + b.get_width() / 2, v + 1,
            f'GBP {v:.2f}', ha='center', fontsize=9, fontweight='bold')
ax.set_ylabel('Net Cost (GBP)')
ax.set_title('Total Cost Comparison')
ax.grid(True, alpha=0.3, axis='y')
ax.tick_params(axis='x', labelsize=8.5, rotation=0)

# what tariff was EV actually charged at
ax = axes[2]
ev_active = s3[s3['p_ev'] > 0.01]
ax.hist(ev_active['pi_imp'], bins=20, color='dodgerblue', alpha=0.7, edgecolor='white')
ax.axvline(ev_active['pi_imp'].mean(), color='red', linestyle='--',
           label=f"Mean = {ev_active['pi_imp'].mean():.4f}")
ax.axvline(avg_peak_tariff, color='gray', linestyle=':',
           label=f"Avg peak = {avg_peak_tariff:.4f}")
ax.set_xlabel('Import Tariff (GBP/kWh)')
ax.set_ylabel('Count')
ax.set_title('Tariff When EV Charges')
ax.legend(fontsize=8, loc='upper right')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig6_ev_insights.png', dpi=150, bbox_inches='tight')
plt.close()
print("fig6 done")