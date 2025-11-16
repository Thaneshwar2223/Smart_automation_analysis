import pandas as pd
import numpy as np

df = pd.read_csv("manufacturing_6G_dataset.csv", parse_dates=['Timestamp'])

# Remove missing/duplicate entries
df.dropna(inplace=True)
df.drop_duplicates(inplace=True)

# Optional: Normalize columns for easier comparison
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
df[['Temperature_C','Vibration_Hz','Power_Consumption_kW']] = scaler.fit_transform(
    df[['Temperature_C','Vibration_Hz','Power_Consumption_kW']]
)

# Compute correlation
corr = df[['Temperature_C', 'Vibration_Hz', 'Power_Consumption_kW',
           'Quality_Control_Defect_Rate_%', 'Production_Speed_units_per_hr']].corr()

import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(10,6))
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Correlation between Machine Parameters")
#plt.show(block='False')
#from IPython.display import display
#display(plt.gcf())
plt.savefig("heatmap.png", dpi=300, bbox_inches='tight')

network_quality_corr = df[['Network_Latency_ms', 'Packet_Loss_%',
                           'Quality_Control_Defect_Rate_%', 'Production_Speed_units_per_hr']].corr()

sns.heatmap(network_quality_corr, annot=True, cmap='crest')
plt.title("Network Influence on Production & Quality")
plt.savefig("network_influence.png", dpi=300, bbox_inches='tight')


# Optional: scatter plot
sns.scatterplot(x='Network_Latency_ms', y='Quality_Control_Defect_Rate_%', hue='Machine_ID', data=df)
plt.title("Latency vs Defect Rate")
plt.savefig("latency.png", dpi=300, bbox_inches='tight')


# Compute energy per unit production
df['Energy_per_Unit'] = df['Power_Consumption_kW'] / df['Production_Speed_units_per_hr']

# Average by machine
efficiency_summary = df.groupby('Machine_ID')['Energy_per_Unit'].mean().reset_index()
efficiency_summary['Efficiency_Rank'] = efficiency_summary['Energy_per_Unit'].rank(ascending=True)

print(efficiency_summary.sort_values('Efficiency_Rank'))


sns.pairplot(df[['Power_Consumption_kW', 'Production_Speed_units_per_hr',
                 'Network_Latency_ms', 'Quality_Control_Defect_Rate_%']],
             diag_kind='kde')
plt.suptitle("Multi-Factor Relationship in Manufacturing", y=1.02)
plt.savefig("factor_relationship.png", dpi=300, bbox_inches='tight')


report = {
    'Top_Efficient_Machines': list(efficiency_summary.nsmallest(3, 'Energy_per_Unit')['Machine_ID']),
    'Highest_Defect_Rate_Machines': list(df.groupby('Machine_ID')['Quality_Control_Defect_Rate_%'].mean().nlargest(3).index),
    'High_Latency_Impact': df['Network_Latency_ms'].corr(df['Production_Speed_units_per_hr'])
}

clean_report = {k: (v if isinstance(v, list) else [v]) for k, v in report.items()}

df_report = pd.Series(report, name='Result').to_frame()
print(df_report)
