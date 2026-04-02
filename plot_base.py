# Figures 1-3 for EGS Case A report
# Reads the raw dataset + pre-computed strategy results and plots:
#   fig1 - typical day profiles
#   fig2 - 30-day cost comparison bars
#   fig3 - SOC comparison (full + zoomed)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# battery specs
dt = 0.5
eta_ch = 0.95
eta_dis = 0.95
E_init = 2.5
E_max = 5.0

# load everything
df = pd.read_csv('caseA_smart_home_30min_summer.csv', parse_dates=['timestamp'])
s1 = pd.read_csv('strategy1_results.csv', parse_dates=['timestamp'])
s2 = pd.read_csv('strategy2_results.csv', parse_dates=['timestamp'])


def build_soc(p_ch, p_dis):
    """reconstruct SOC timeseries from charge/discharge arrays"""
    T = len(p_ch)
    E = np.zeros(T + 1)
    E[0] = E_init
    for t in range(T):
        E[t + 1] = E[t] + eta_ch * p_ch[t] * dt - (1.0 / eta_dis) * p_dis[t] * dt
    return E


soc1 = build_soc(s1['p_ch'].values, s1['p_dis'].values)
soc2 = build_soc(s2['p_ch'].values, s2['p_dis'].values)

# no-battery reference: surplus exported, deficit imported
pv = df['pv_kw'].values
load = df['base_load_kw'].values
pi_imp = df['import_tariff_gbp_per_kwh'].values
pi_exp = df['export_price_gbp_per_kwh'].values
g_nb = np.maximum(load - pv, 0)
e_nb = np.maximum(pv - load, 0)

# ---- Fig 1: average day profile (PV, load, net, tariff) ----

df['hour'] = df['timestamp'].dt.hour + df['timestamp'].dt.minute / 60

avg = df.groupby('hour').agg({
    'pv_kw': 'mean',
    'base_load_kw': 'mean',
    'import_tariff_gbp_per_kwh': 'mean',
    'export_price_gbp_per_kwh': 'mean',
}).reset_index()

hours = avg['hour']
pv_mean = avg['pv_kw']
load_mean = avg['base_load_kw']
imp_mean = avg['import_tariff_gbp_per_kwh']
exp_mean = avg['export_price_gbp_per_kwh']

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Typical Day Profiles (Mean over 30 Days)',
             fontsize=14, fontweight='bold')

# pv & load
ax = axes[0]
ax.plot(hours, pv_mean, color='orange', linewidth=2, label='PV')
ax.plot(hours, load_mean, color='steelblue', linewidth=2, label='Load')
ax.set_xlabel('Hour of Day')
ax.set_ylabel('Power (kW)')
ax.set_title('PV & Load')
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 24)
ax.set_xticks(range(0, 25, 4))

# net load: red = deficit, green = surplus
ax = axes[1]
net_mean = load_mean - pv_mean
ax.fill_between(hours, net_mean, where=net_mean >= 0,
                color='red', alpha=0.4, label='Deficit')
ax.fill_between(hours, net_mean, where=net_mean < 0,
                color='green', alpha=0.4, label='Surplus')
ax.axhline(0, color='black', linewidth=0.5)
ax.set_xlabel('Hour of Day')
ax.set_ylabel('Power (kW)')
ax.set_title('Net Load (Load - PV)')
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 24)
ax.set_xticks(range(0, 25, 4))

# tariff
ax = axes[2]
ax.plot(hours, imp_mean, color='red', linewidth=2, label='Import')
ax.plot(hours, exp_mean, color='green', linewidth=2, label='Export')
ax.set_xlabel('Hour of Day')
ax.set_ylabel('Price (GBP/kWh)')
ax.set_title('Tariff Pattern')
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 24)
ax.set_xticks(range(0, 25, 4))

plt.tight_layout()
plt.savefig('fig1_typical_day.png', dpi=150, bbox_inches='tight')
plt.close()
print("fig1 done")

# ---- Fig 2: bar chart comparing 3 scenarios over 30 days ----

peak_mask = (df['timestamp'].dt.hour >= 16) & (df['timestamp'].dt.hour < 21)

cost_nb = np.sum((pi_imp * g_nb - pi_exp * e_nb) * dt)
cost_s1 = np.sum((s1['pi_imp'] * s1['g_imp'] - s1['pi_exp'] * s1['e_exp']) * dt)
cost_s2 = np.sum((s2['pi_imp'] * s2['g_imp'] - s2['pi_exp'] * s2['e_exp']) * dt)

import_nb = np.sum(g_nb) * dt
import_s1 = np.sum(s1['g_imp']) * dt
import_s2 = np.sum(s2['g_imp']) * dt

peak_nb = np.sum(g_nb[peak_mask.values]) * dt
peak_s1 = np.sum(s1.loc[peak_mask, 'g_imp']) * dt
peak_s2 = np.sum(s2.loc[peak_mask, 'g_imp']) * dt

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('30-Day Strategy Comparison: No Battery vs Self-Consumption vs LP',
             fontsize=13, fontweight='bold')

labels = ['No Batt.', 'S1: Self-Cons.', 'S2: LP Opt.']
bar_colors = ['gray', 'steelblue', 'darkorange']

# cost
ax = axes[0]
vals = [cost_nb, cost_s1, cost_s2]
bars = ax.bar(labels, vals, color=bar_colors, alpha=0.8)
ax.set_ylabel('GBP')
ax.set_title('Net Electricity Cost')
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.3,
            f'GBP {v:.2f}', ha='center', fontsize=9, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
ax.tick_params(axis='x', labelsize=8.5, rotation=0)

# peak import
ax = axes[1]
vals = [peak_nb, peak_s1, peak_s2]
bars = ax.bar(labels, vals, color=bar_colors, alpha=0.8)
ax.set_ylabel('kWh')
ax.set_title('Peak-Hour Import (16-21h)')
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.3,
            f'{v:.1f}', ha='center', fontsize=9, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
ax.tick_params(axis='x', labelsize=8.5, rotation=0)

# total import
ax = axes[2]
vals = [import_nb, import_s1, import_s2]
bars = ax.bar(labels, vals, color=bar_colors, alpha=0.8)
ax.set_ylabel('kWh')
ax.set_title('Total Grid Import')
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 2,
            f'{v:.1f}', ha='center', fontsize=9, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
ax.tick_params(axis='x', labelsize=8.5, rotation=0)

plt.tight_layout()
plt.savefig('fig2_summary_compare.png', dpi=150, bbox_inches='tight')
plt.close()
print("fig2 done")

# ---- Fig 3: SOC trajectories (full 30d + zoomed 4 days) ----

fig, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=False)
fig.suptitle('SOC Comparison: Self-Consumption vs LP Optimisation',
             fontsize=14, fontweight='bold')

# top: full 30 days
ax = axes[0]
ax.plot(s1['timestamp'], soc1[:-1],
        color='steelblue', alpha=0.8, linewidth=0.8,
        label='Strategy 1 (Self-consumption)')
ax.plot(s2['timestamp'], soc2[:-1],
        color='darkorange', alpha=0.8, linewidth=0.8,
        label='Strategy 2 (LP)')
ax.axhline(0, color='red', linestyle=':', alpha=0.3)
ax.axhline(5, color='red', linestyle=':', alpha=0.3)
ax.set_ylabel('SOC (kWh)')
ax.set_title('30-Day SOC Trajectories')
ax.legend(loc='upper left', fontsize=9)
ax.grid(True, alpha=0.3)
ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))

# bottom: zoom into jul 8-12 to show peak-hour behaviour
zoom_start = '2025-07-08'
zoom_end = '2025-07-12'
mask_zoom = (s1['timestamp'] >= zoom_start) & (s1['timestamp'] < zoom_end)
idx_zoom = s1[mask_zoom].index

ax = axes[1]

# highlight peak tariff windows
for day_offset in range(4):
    d = pd.Timestamp(zoom_start) + pd.Timedelta(days=day_offset)
    ax.axvspan(d + pd.Timedelta(hours=16),
               d + pd.Timedelta(hours=21),
               alpha=0.08, color='red')

ax.plot(s1.loc[mask_zoom, 'timestamp'], soc1[idx_zoom],
        color='steelblue', linewidth=1.5, label='S1 (Self-consumption)')
ax.plot(s2.loc[mask_zoom, 'timestamp'], soc2[idx_zoom],
        color='darkorange', linewidth=1.5, label='S2 (LP)')
ax.axhline(0, color='red', linestyle=':', alpha=0.3)
ax.axhline(5, color='red', linestyle=':', alpha=0.3)

ax.set_ylabel('SOC (kWh)')
ax.set_title(f' {zoom_start} to {zoom_end} (red shading = peak tariff 16h-21h)')
ax.legend(loc='upper left', fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_xlabel('Date')

plt.tight_layout()
plt.savefig('fig3_soc_compare.png', dpi=150, bbox_inches='tight')
plt.close()
print("fig3 done")