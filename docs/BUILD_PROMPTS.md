# Step-by-step prompts to use with ChatGPT

Use one prompt at a time. Share your real column names or screenshots when asked; do not let the assistant guess dataset structure.

1. **Inspect files:** "I am building my individual Solar Power Generation Data Science project. Here are the CSV filenames, shapes, column names and first five rows. Explain each column and identify possible timestamp and plant/inverter keys. Do not write merge code yet."
2. **Data quality:** "Guide me through missing values, duplicates, data types, invalid values and outlier investigation for these actual columns. Explain why each treatment is appropriate; do not delete valid high-generation observations automatically."
3. **Merge:** "Given these two schemas and timestamp samples, help me determine the correct join keys and time granularity. Check duplicate keys and row counts before and after merging."
4. **EDA:** "Help me create univariate, bivariate and multivariate plots for solar generation, irradiance and weather. For every plot, state the question it answers and how to interpret it."
5. **Statistics:** "Suggest suitable correlation analysis and, only if justified by my research question and assumptions, a hypothesis test. Explain assumptions and limitations."
6. **Features:** "Recommend defensible time/weather features for predicting DC and AC power. Explain leakage risks and which columns must not be used as predictors."
7. **Modeling:** "Build a beginner-friendly regression pipeline with Linear Regression as my main model. Compare it with a simple baseline and one justified alternative. Use a chronological split if appropriate and explain every line."
8. **Evaluation:** "Evaluate DC and AC predictions with MAE, RMSE and R-squared. Explain residual plots, errors by time/weather conditions, and how to avoid overclaiming."
9. **Dashboard:** "Build my Streamlit dashboard step by step using my verified processed data and saved model. Include filters, trend charts, actual-versus-predicted views and clear units."
10. **Report/viva:** "Use my actual results to help write each required report section and prepare likely viva questions. Do not invent findings, metrics or dataset facts."
11. **GitHub:** "Guide me through one feature branch, meaningful commits and a Pull Request for the stage I just completed."
