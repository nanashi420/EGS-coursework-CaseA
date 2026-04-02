# appendix figures A1, A2, A3
# A1 - sunny day deep dive (jul 9)
# A2 - avg hourly dispatch patterns
# A3 - PV ratio correlation + tariff sensitivity

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from numpy.polynomial.polynomial import polyfit

# battery params
dt      = 0.5
eta_ch  = 0.95
eta_dis = 0.95
E_init  = 2.5
E_max   = 5.0

# load data
df = pd.read_csv('caseA_smart_home_30min_summer.csv', parse_dates=['timestamp'])
s1 = pd.read_csv('strategy1_results.csv', parse_dates=['timestamp'])
s2 = pd.read_csv('strategy2_results.csv', parse_dates=['timestamp'])

def build_soc(p_ch, p_dis):
    """rebuild SOC from charge/discharge"""
    T = len(p_ch)
    E = np.zeros(T + 1)
    E[0] = E_init
    for t in range(T):
        E[t+1] = E[t] + eta_ch * p_ch[t] * dt - (1.0 / eta_dis) * p_dis[t] * dt
    return E

soc1 = build_soc(s1['p_ch'].values, s1['p_dis'].values)
soc2 = build_soc(s2['p_ch'].values, s2['p_dis'].values)

pv     = df['pv_kw'].values
load   = df['base_load_kw'].values
pi_imp = df['import_tariff_gbp_per_kwh'].values
pi_exp = df['export_price_gbp_per_kwh'].values
g_nb   = np.maximum(load - pv, 0)
e_nb   = np.maximum(pv - load, 0)
peak_mask = (df['timestamp'].dt.hour >= 16) & (df['timestamp'].dt.hour < 21)


# ---- A1: sunny day comparison (jul 9) ----

day = pd.Timestamp('2025-07-09').date()
m1 = s1[s1['timestamp'].dt.date == day]
m2 = s2[s2['timestamp'].dt.date == day]
hours = m1['timestamp'].dt.hour + m1['timestamp'].dt.minute / 60

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Sunny Day (July 9): Self-Consumption vs LP Optimisation',
             fontsize=14, fontweight='bold')

for col, (m, soc, label) in enumerate([
    (m1, soc1, 'S1: Self-Consumption'),
    (m2, soc2, 'S2: LP Optimisation')
]):
    idx = m.index

    # energy sources stacked
    ax = axes[0][col]
    ax.stackplot(hours,
        m['pv_kw'].values, m['p_dis'].values, m['g_imp'].values,
        labels=['PV', 'Battery Dis.', 'Grid Import'],
        colors=['orange', 'teal', 'red'], alpha=0.7)
    ax.plot(hours, m['load_kw'].values, 'k-', linewidth=2, label='Load')
    ax.set_ylabel('Power (kW)')
    ax.set_title(f'{label} - Sources')
    ax.legend(loc='upper left', fontsize=7)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 24)

    # SOC with tariff overlaid
    ax1 = axes[1][col]
    ax1.plot(hours, soc[idx], color='teal', linewidth=2, label='SOC')
    ax1.fill_between(hours, soc[idx], alpha=0.2, color='teal')
    ax1.set_ylabel('SOC (kWh)', color='teal')
    ax1.set_ylim(-0.3, 5.5)
    ax2 = ax1.twinx()
    ax2.plot(hours, m['pi_imp'].values, color='red', linewidth=1, alpha=0.6,
             label='Import Tariff')
    ax2.set_ylabel('Tariff (GBP/kWh)', color='red')
    ax1.axvspan(16, 21, alpha=0.1, color='red')
    ax1.set_xlabel('Hour')
    ax1.set_title(f'{label} - SOC & Tariff')
    lines1, labs1 = ax1.get_legend_handles_labels()
    lines2, labs2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labs1 + labs2, loc='upper left', fontsize=7)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, 24)

# KPI bars for the day
ax = axes[0][2]
peak_mask_day = (m1['timestamp'].dt.hour >= 16) & (m1['timestamp'].dt.hour < 21)
categories = ['Net Cost\n(GBP)', 'Import\n(kWh)', 'Export\n(kWh)', 'Peak Import\n(kWh)']
vals1 = [
    np.sum(m1['pi_imp'] * m1['g_imp'] * dt) - np.sum(m1['pi_exp'] * m1['e_exp'] * dt),
    np.sum(m1['g_imp']) * dt,
    np.sum(m1['e_exp']) * dt,
    np.sum(m1.loc[peak_mask_day, 'g_imp']) * dt
]
vals2 = [
    np.sum(m2['pi_imp'] * m2['g_imp'] * dt) - np.sum(m2['pi_exp'] * m2['e_exp'] * dt),
    np.sum(m2['g_imp']) * dt,
    np.sum(m2['e_exp']) * dt,
    np.sum(m2.loc[peak_mask_day, 'g_imp']) * dt
]
x = np.arange(len(categories))
w = 0.35
bars1 = ax.bar(x - w/2, vals1, w, color='steelblue', alpha=0.8, label='S1')
bars2 = ax.bar(x + w/2, vals2, w, color='darkorange', alpha=0.8, label='S2')
ax.set_xticks(x)
ax.set_xticklabels(categories, fontsize=8)
ax.set_title('Day KPI Comparison')
ax.legend(loc='upper right', fontsize=8)
ax.grid(True, alpha=0.3, axis='y')
for b in bars1:
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.02,
            f'{b.get_height():.2f}', ha='center', fontsize=7)
for b in bars2:
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.02,
            f'{b.get_height():.2f}', ha='center', fontsize=7)

# battery charge/discharge actions side by side
ax = axes[1][2]
ax.plot(hours, m1['p_ch'].values, 'b-', linewidth=1.5, alpha=0.7, label='S1 Charge')
ax.plot(hours, -m1['p_dis'].values, 'b--', linewidth=1.5, alpha=0.7, label='S1 Discharge')
ax.plot(hours, m2['p_ch'].values, 'r-', linewidth=1.5, alpha=0.7, label='S2 Charge')
ax.plot(hours, -m2['p_dis'].values, 'r--', linewidth=1.5, alpha=0.7, label='S2 Discharge')
ax.axhline(0, color='black', linewidth=0.5)
ax.axvspan(16, 21, alpha=0.1, color='red')
ax.set_xlabel('Hour')
ax.set_ylabel('Power (kW)')
ax.set_title('Battery Actions')
ax.legend(fontsize=7, loc='upper left')
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 24)

plt.tight_layout()
plt.savefig('figA1_sunny_day_compare.png', dpi=150, bbox_inches='tight')
plt.close()
print("A1 done")


# ---- A2: avg hourly dispatch ----

s1['hour'] = s1['timestamp'].dt.hour + s1['timestamp'].dt.minute / 60
s2['hour'] = s2['timestamp'].dt.hour + s2['timestamp'].dt.minute / 60

avg1 = s1.groupby('hour').agg({
    'p_ch': 'mean', 'p_dis': 'mean', 'g_imp': 'mean', 'e_exp': 'mean',
    'pi_imp': 'mean'
}).reset_index()

avg2 = s2.groupby('hour').agg({
    'p_ch': 'mean', 'p_dis': 'mean', 'g_imp': 'mean', 'e_exp': 'mean',
    'pi_imp': 'mean'
}).reset_index()

fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle('Average Hourly Dispatch Patterns', fontsize=14, fontweight='bold')

for col, (avg, label) in enumerate([
    (avg1, 'S1: Self-Consumption'),
    (avg2, 'S2: LP Optimisation')
]):
    # battery charge/discharge bars
    ax = axes[0][col]
    ax.bar(avg['hour'], avg['p_ch'], width=0.45, color='blue', alpha=0.6, label='Charging')
    ax.bar(avg['hour'], -avg['p_dis'], width=0.45, color='teal', alpha=0.6, label='Discharging')
    ax.axhline(0, color='black', linewidth=0.5)
    ax.axvspan(16, 21, alpha=0.1, color='red', label='Peak tariff')
    ax.set_ylabel('Avg Power (kW)')
    ax.set_title(f'{label}\nBattery Actions')
    ax.legend(fontsize=7, loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 24)
    ax.set_xlabel('Hour')

    # grid import/export with tariff overlay
    ax = axes[1][col]
    ax.bar(avg['hour'], avg['g_imp'], width=0.45, color='red', alpha=0.6, label='Grid Import')
    ax.bar(avg['hour'], -avg['e_exp'], width=0.45, color='green', alpha=0.6, label='Grid Export')
    ax.axhline(0, color='black', linewidth=0.5)
    ax.axvspan(16, 21, alpha=0.1, color='red', label='Peak tariff')
    ax2 = ax.twinx()
    ax2.plot(avg['hour'], avg['pi_imp'], 'r-', linewidth=2, alpha=0.5, label='Import Tariff')
    ax2.set_ylabel('GBP/kWh', color='red', fontsize=9)
    ax.set_ylabel('Avg Power (kW)')
    ax.set_title(f'{label}\nGrid Interaction & Tariff')
    lines1, labs1 = ax.get_legend_handles_labels()
    lines2, labs2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labs1 + labs2, fontsize=7, loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 24)
    ax.set_xlabel('Hour')

plt.tight_layout()
plt.savefig('figA2_hourly_patterns.png', dpi=150, bbox_inches='tight')
plt.close()
print("A2 done")


# ---- A3: PV correlation + sensitivity ----

s1['date'] = s1['timestamp'].dt.date
s2['date'] = s2['timestamp'].dt.date

daily_data = []
for d in s1['date'].unique():
    m1d = s1[s1['date'] == d]
    m2d = s2[s2['date'] == d]
    mask_d = df['timestamp'].dt.date == d

    pv_day   = np.sum(m1d['pv_kw']) * dt
    load_day = np.sum(m1d['load_kw']) * dt

    cost_nb_d = np.sum((pi_imp[mask_d] * g_nb[mask_d] -
                        pi_exp[mask_d] * e_nb[mask_d]) * dt)
    cost_s1_d = np.sum((m1d['pi_imp'] * m1d['g_imp'] -
                        m1d['pi_exp'] * m1d['e_exp']) * dt)
    cost_s2_d = np.sum((m2d['pi_imp'] * m2d['g_imp'] -
                        m2d['pi_exp'] * m2d['e_exp']) * dt)

    daily_data.append({
        'pv_ratio': pv_day / load_day,
        'saving_s1': cost_nb_d - cost_s1_d,
        'saving_s2': cost_nb_d - cost_s2_d,
        'lp_advantage': cost_s1_d - cost_s2_d
    })

dd = pd.DataFrame(daily_data)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Engineering Insight: When Does Each Strategy Excel?',
             fontsize=14, fontweight='bold')

# savings vs PV ratio
ax = axes[0]
ax.scatter(dd['pv_ratio'], dd['saving_s1'], color='steelblue',
           alpha=0.7, s=50, label='S1')
ax.scatter(dd['pv_ratio'], dd['saving_s2'], color='darkorange',
           alpha=0.7, s=50, label='S2')
ax.set_xlabel('Daily PV/Load Ratio')
ax.set_ylabel('Daily Saving vs No Battery (GBP)')
ax.set_title('PV Ratio vs Battery Saving')
ax.legend(fontsize=8, loc='upper left')
ax.grid(True, alpha=0.3)

# LP advantage scatter with trend line
ax = axes[1]
colors_scatter = ['green' if v > 0 else 'red' for v in dd['lp_advantage']]
ax.scatter(dd['pv_ratio'], dd['lp_advantage'], c=colors_scatter, alpha=0.7, s=50)
ax.axhline(0, color='black', linewidth=0.5)
ax.set_xlabel('Daily PV/Load Ratio')
ax.set_ylabel('LP Advantage over Self-Cons. (GBP)')
ax.set_title('When Does LP Win?\n(green = LP better)')
ax.grid(True, alpha=0.3)
coeffs = polyfit(dd['pv_ratio'], dd['lp_advantage'], 1)
x_fit = np.linspace(dd['pv_ratio'].min(), dd['pv_ratio'].max(), 50)
y_fit = coeffs[0] + coeffs[1] * x_fit
ax.plot(x_fit, y_fit, 'k--', alpha=0.5, linewidth=1)
corr = np.corrcoef(dd['pv_ratio'], dd['lp_advantage'])[0, 1]
ax.text(0.95, 0.95, f'r = {corr:.3f}', transform=ax.transAxes,
        fontsize=10, va='top', ha='right')

# tariff sensitivity sweep
ax = axes[2]
factors = np.linspace(0.5, 3.0, 20)
costs_s1_sens, costs_s2_sens, costs_nb_sens = [], [], []
offpeak_avg = 0.12

for f in factors:
    pi_mod = pi_imp.copy()
    pi_mod[peak_mask.values] = offpeak_avg + f * (pi_imp[peak_mask.values] - offpeak_avg)
    c_nb = np.sum((pi_mod * g_nb - pi_exp * e_nb) * dt)
    c_s1 = np.sum((pi_mod * s1['g_imp'].values - pi_exp * s1['e_exp'].values) * dt)
    c_s2 = np.sum((pi_mod * s2['g_imp'].values - pi_exp * s2['e_exp'].values) * dt)
    costs_nb_sens.append(c_nb)
    costs_s1_sens.append(c_s1)
    costs_s2_sens.append(c_s2)

ax.plot(factors, np.array(costs_nb_sens) - np.array(costs_s1_sens),
        'b-', linewidth=2, label='S1 saving vs NB')
ax.plot(factors, np.array(costs_nb_sens) - np.array(costs_s2_sens),
        'r-', linewidth=2, label='S2 saving vs NB')
ax.plot(factors, np.array(costs_s1_sens) - np.array(costs_s2_sens),
        'g--', linewidth=2, label='LP advantage over S1')
ax.axvline(1.0, color='gray', linestyle=':', alpha=0.5, label='Actual tariff')
ax.set_xlabel('Peak Tariff Scale Factor')
ax.set_ylabel('Saving (GBP)')
ax.set_title('Sensitivity: Peak Tariff Premium')
ax.legend(fontsize=7, loc='upper left')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figA3_insights_deep.png', dpi=150, bbox_inches='tight')
plt.close()
print("A3 done")