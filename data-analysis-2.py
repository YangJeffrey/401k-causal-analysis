import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

df = pd.read_csv('401k_cleaned.csv')

fig1, ax1 = plt.subplots(figsize=(10, 8))
corr_vars = ['p401', 'e401', 'tw', 'inc', 'age', 'educ', 'pira', 'db', 'hown']
correlation_matrix = df[corr_vars].corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
            square=True, ax=ax1, fmt='.2f', cbar_kws={"shrink": .8})
ax1.set_title('Correlation Matrix of Key Variables', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('correlation_matrix.png', dpi=150, bbox_inches='tight')
plt.show()

fig2, ax2 = plt.subplots(figsize=(10, 6))
participants = df[df['p401'] == 1]['tw']
non_participants = df[df['p401'] == 0]['tw']
ax2.hist([non_participants, participants], bins=30, alpha=0.6, 
         label=['Non-participants', 'Participants'], color=['coral', 'seagreen'])
ax2.set_title('Total Wealth Distribution by 401(k) Status', fontsize=14, fontweight='bold')
ax2.set_xlabel('Total Wealth ($)', fontsize=12)
ax2.set_ylabel('Frequency', fontsize=12)
ax2.legend(fontsize=11)
ax2.set_xlim(0, 200000)
ax2.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('wealth_distribution.png', dpi=150, bbox_inches='tight')
plt.show()

fig3, ax3 = plt.subplots(figsize=(10, 6))
participation_by_age = df.groupby(pd.cut(df['age'], bins=[25, 35, 45, 55, 65]))['p401'].mean()
participation_by_age.plot(kind='bar', ax=ax3, color='steelblue')
ax3.set_title('401(k) Participation Rate by Age Group', fontsize=14, fontweight='bold')
ax3.set_xlabel('Age Group', fontsize=12)
ax3.set_ylabel('Participation Rate', fontsize=12)
ax3.set_xticklabels(['25-35', '35-45', '45-55', '55-65'], rotation=0)
ax3.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('participation_by_age.png', dpi=150, bbox_inches='tight')
plt.show()