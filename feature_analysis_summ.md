## Feature Importance, IV and SHAP Analysis — Key Findings

The combined analysis of **XGBoost feature importance, Information Value (IV), and SHAP values** highlights the importance of **macroeconomic conditions, campaign timing, and previous customer interactions** in predicting term-deposit subscription.

**Key findings:**

- **Macroeconomic indicators:** `nr.employed`, `emp.var.rate`, `euribor3m`, `cons.price.idx`, and `cons.conf.idx` collectively provide substantial predictive information. **`nr.employed` is the most influential feature** across the model-based importance and SHAP analyses.

- **Previous campaign interactions:** `poutcome`, `pdays`, and `previous` provide useful information about customer interaction history. The **engineered flags** also contribute to model predictions, suggesting that distinguishing between previous contact and no previous contact may be useful.

- **Campaign timing:** `month`, `quarter`, and `day_of_week` contribute to the model's predictions. The category-level analysis indicates that **the contribution varies across individual months, quarters, and weekdays**.

- **Customer characteristics:** `age`, `job`, and `education` provide additional predictive information. `marital` has comparatively lower contribution across the three measures.

- **Financial indicators:** `loan`, `housing`, and `default` show relatively limited overall contribution, making them **candidates for further feature-ablation experiments**.
