import pandas as pd

# 1. Load the dataset
df = pd.read_csv('prediction_results.csv')

# 2. Define critical issues that need immediate action
critical_ratings = ['Dirty', 'Unclean', 'Stained', 'Missing']

# 3. ACTION: High Confidence Critical Issues -> Auto-dispatch Work Order
# These are issues the AI is sure about and need immediate fixing.
high_conf_critical = df[(df['Predicted_Rating'].isin(critical_ratings)) & (df['Rating_Confidence'] >= 0.60)].copy()
high_conf_critical['Agent_Action'] = 'Auto-Dispatch Work Order'
high_conf_critical['Priority'] = 'High'

# 4. REFLECTION: Low Confidence Issues -> Human Review / Second Pass
# These are predictions where the AI is unsure.
low_conf = df[df['Rating_Confidence'] < 0.60].copy()
low_conf['Agent_Action'] = 'Flag for Manual Review (Low Confidence)'
low_conf['Priority'] = 'Medium'

# 5. Combine the triaged items
triaged_df = pd.concat([high_conf_critical, low_conf])

# Sort by Priority (High to Medium) and Confidence
triaged_df = triaged_df.sort_values(by=['Priority', 'Rating_Confidence'], ascending=[True, False])

# 6. Save to a new CSV for the downstream system (e.g., your facility management API)
output_file = 'agentic_triage_actions.csv'
triaged_df.to_csv(output_file, index=False)

print(f"Saved {len(triaged_df)} actionable items to {output_file}")