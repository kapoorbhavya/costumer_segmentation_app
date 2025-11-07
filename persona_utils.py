import numpy as np
import pandas as pd


def generate_detailed_persona(row):
    """Return a richer persona string for a DataFrame row.
    Expects columns: 'Gender' or 'Gender_Male', 'Age', 'Annual Income (k$)', 'Spending Score (1-100)'.
    """
    # Support either encoded column or original
    gender = None
    if 'Gender' in row:
        gender = row['Gender']
    elif 'Gender_Male' in row:
        gender = 'Female' if row['Gender_Male'] > 0.5 else 'Male'
    else:
        gender = 'Unknown'

    age = row.get('Age', np.nan)
    income = row.get('Annual Income (k$)', np.nan)
    spend = row.get('Spending Score (1-100)', np.nan)

    if pd.isna(age) or pd.isna(income) or pd.isna(spend):
        return "Persona information incomplete"

    # Define age group
    if age < 25:
        age_group = "young adults"
    elif 25 <= age < 40:
        age_group = "working professionals"
    elif 40 <= age < 60:
        age_group = "middle-aged customers"
    else:
        age_group = "senior customers"

    # Combine demographic + behavioral patterns
    if income >= 70 and spend >= 60:
        return f"Premium {gender} {age_group} – high income, high spending, and strong interest in luxury or branded items."
    elif income >= 70 and spend < 40:
        return f"Wealthy but Cautious {gender} {age_group} – high income but careful spenders, value practicality over impulse."
    elif income < 40 and spend >= 60:
        return f"Aspirational {gender} {age_group} – lower income but high spending tendency, likely motivated by trends or social influence."
    elif income < 40 and spend < 40:
        return f"Budget-minded {gender} {age_group} – cost-conscious buyers, focus on savings and essentials."
    else:
        return f"🎯 Balanced {gender} {age_group} – moderate income and spending, stable and consistent shopping behavior."


def generate_data_driven_persona_safe(gender_input, age, income, spend, cluster_label, cluster_summary):
    """
    Robust persona generator for a new customer.
    - gender_input: 'Male'/'Female' (case-insensitive accepted)
    - age, income, spend: numeric values
    - cluster_label: integer cluster id
    - cluster_summary: DataFrame with columns 'Annual Income (k$)' and 'Spending Score (1-100)'
    Returns a short human-readable persona string.
    """
    if not isinstance(cluster_summary, pd.DataFrame):
        raise TypeError("cluster_summary must be a pandas DataFrame")

    # Normalize gender
    gnorm = gender_input.lower() if isinstance(gender_input, str) else str(gender_input)
    if gnorm not in ('male', 'female'):
        raise ValueError("gender_input must be 'male' or 'female'")

    # Resolve cluster stats
    try:
        idx = int(cluster_label)
    except Exception:
        idx = cluster_label

    cluster_stats = None
    try:
        cluster_stats = cluster_summary.loc[idx]
    except Exception:
        try:
            cluster_stats = cluster_summary.iloc[int(idx)]
        except Exception:
            raise KeyError(f"Cluster {cluster_label} not found in cluster_summary")

    avg_income = float(cluster_stats['Annual Income (k$)'])
    avg_spend = float(cluster_stats['Spending Score (1-100)'])

    # Age group
    if age < 25:
        age_group = "young adult"
    elif 25 <= age < 40:
        age_group = "working professional"
    elif 40 <= age < 60:
        age_group = "middle-aged individual"
    else:
        age_group = "senior citizen"

    # Income comparison (±15%)
    if income > avg_income * 1.15:
        income_profile = "a higher-than-average earner for their cluster"
    elif income < avg_income * 0.85:
        income_profile = "a lower-than-average earner for their cluster"
    else:
        income_profile = "an average earner within their group"

    # Spending comparison (±15%)
    if spend > avg_spend * 1.15:
        spending_profile = "who spends more than typical cluster members"
    elif spend < avg_spend * 0.85:
        spending_profile = "who spends more cautiously than peers"
    else:
        spending_profile = "whose spending aligns closely with the group norm"

    persona_text = (
        f"A {gnorm.capitalize()} {age_group} who is {income_profile} and {spending_profile}. "
        f"Assigned to Cluster {cluster_label}."
    )
    # Append cluster persona if present
    if 'Persona' in cluster_summary.columns:
        try:
            p = cluster_stats.get('Persona') if hasattr(cluster_stats, 'get') else cluster_stats['Persona']
            if p is not None:
                persona_text += f" Typical cluster persona: {p}"
        except Exception:
            pass

    return persona_text
