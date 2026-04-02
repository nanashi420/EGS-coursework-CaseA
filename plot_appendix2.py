# appendix figures A4, A5
# A4 - grid-charging analysis (when + at what price)
# A5 - EV strategy 30-day overview

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# params
dt      = 0.5
eta_ch  = 0.95
eta_dis = 0.95
E_init  = 2.5

# load data
df = pd.read_csv('caseA_smart_home_30min_summer.csv', parse_dates=['timestamp'])
s2 = pd.read_csv('strategy2_results.csv', parse_dates=['timestamp'])
s3 = pd.read_csv('strategy3_ev_results.csv', parse_dates=['timestamp'])

def build_soc(p_ch, p_dis):
    """rebuild SOC from charge/discharge"""
    T = len(p_ch)
    E = np.zeros(T + 1)
    E[0] = E_init
    for t in range(T):
        E[t+1] = E[t] + eta_ch * p_ch[t] * dt - (1.0 / eta_dis) * p_dis[t] * dt
    return E

soc3 = build_soc(s3['p_ch'].values, s3['p_dis'].values)


# ---- A4: when does LP charge from grid? ----

# find timesteps where LP is importing AND charging at the same time
grid_ch_mask = (s2['g_imp'] > 0.01) & (s2['p_ch'] > 0.01)
grid_ch = s2[grid_ch_mask].copy()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('LP Grid-Charging Behaviour', fontsize=14, fontweight='bold')

# hourly distribution
ax = axes[0]
hour_counts = grid_ch['timestamp'].dt.hour.value_counts().sort_index()
all_hours = pd.Series(0, index=range(24))
all_hours.update(hour_counts)
colors_h = ['red' if h in range(16, 21) else 'steelblue' for h in range(24)]
ax.bar(range(24), all_hours.values, color=colors_h, alpha=0.7)
ax.set_xlabel('Hour of Day')
ax.set_ylabel('Number of Timesteps')
ax.set_title('Grid-Charging Timesteps by Hour')
ax.axvspan(16, 21, alpha=0.1, color='red', label='Peak tariff')
ax.legend(fontsize=8, loc='upper left')
ax.grid(True, alpha=0.3, axis='y')

# price distribution during grid-charging
ax = axes[1]
ax.hist(grid_ch['pi_imp'], bins=20, color='steelblue', alpha=0.7, edgecolor='white')
ax.axvline(grid_ch['pi_imp'].mean(), color='red', linestyle='--',
           label=f"Mean = {grid_ch['pi_imp'].mean():.4f} GBP/kWh")
ax.set_xlabel('Import Tariff During Grid-Charging (GBP/kWh)')
ax.set_ylabel('Count')
ax.set_title('Import Price When LP Grid-Charges')
ax.legend(fontsize=8, loc='upper right')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figA4_grid_charging.png', dpi=150, bbox_inches='tight')
plt.close()
print("A4 done")


# ---- A5: EV strategy full 30-day view ----

fig, axes = plt.subplots(4, 1, figsize=(16, 14), sharex=True)
fig.suptitle('Strategy 3: LP with EV Integration - 30-Day Results',
             fontsize=15, fontweight='bold')

# SOC
ax = axes[0]
ax.fill_between(s3['timestamp'], soc3[:-1], alpha=0.6, color='teal')
ax.axhline(0, color='red', linestyle=':', alpha=0.5)
ax.axhline(5, color='red', linestyle=':', alpha=0.5)
ax.set_ylabel('SOC (kWh)')
ax.set_title('Battery State of Charge')
ax.set_ylim(-0.3, 5.5)
ax.grid(True, alpha=0.3)

# PV vs combined load
ax = axes[1]
total_load = s3['load_kw'] + s3['p_ev']
ax.fill_between(s3['timestamp'], s3['pv_kw'], alpha=0.5, color='orange', label='PV')
ax.fill_between(s3['timestamp'], -total_load, alpha=0.5, color='steelblue',
                label='Total Load (neg)')
ax.set_ylabel('Power (kW)')
ax.set_title('PV vs Total Load (Base + EV)')
ax.legend(fontsize=8, loc='upper left')
ax.grid(True, alpha=0.3)

# EV charging
ax = axes[2]
ax.fill_between(s3['timestamp'], s3['p_ev'], alpha=0.7, color='dodgerblue',
                label='EV Charge')
ax.set_ylabel('EV Power (kW)')
ax.set_title('EV Charging Schedule')
ax.legend(fontsize=8, loc='upper left')
ax.grid(True, alpha=0.3)

# grid flows
ax = axes[3]
ax.fill_between(s3['timestamp'], s3['g_imp'], alpha=0.5, color='red',
                label='Grid Import')
ax.fill_between(s3['timestamp'], -s3['e_exp'], alpha=0.5, color='green',
                label='Grid Export (neg)')
ax.axhline(0, color='black', linewidth=0.5)
ax.set_ylabel('Power (kW)')
ax.set_title('Grid Import / Export')
ax.legend(fontsize=8, loc='upper left')
ax.set_xlabel('Date')
ax.grid(True, alpha=0.3)

# tidy up x-axis
for ax in axes:
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))

plt.tight_layout()
plt.savefig('figA5_s3_overview.png', dpi=150, bbox_inches='tight')
plt.close()
print("A5 done")