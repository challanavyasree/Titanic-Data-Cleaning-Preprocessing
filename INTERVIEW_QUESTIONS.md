# Task 1 – Interview Questions and Answers

1. **What are the different types of missing data?**  
   - MCAR (Missing Completely At Random): missingness is unrelated to any data.
   - MAR (Missing At Random): missingness is related to other observed variables.
   - MNAR (Missing Not At Random): missingness depends on the missing value itself or an unobserved factor.

2. **How do you handle categorical variables?**  
   Convert categories into numeric form using encoding. Common methods include label encoding and one-hot encoding. The choice depends on whether the categories have a meaningful order.

3. **What is the difference between normalization and standardization?**  
   Normalization commonly rescales values to a fixed range such as 0 to 1. Standardization transforms values to have mean 0 and standard deviation 1.

4. **How do you detect outliers?**  
   Outliers can be detected using boxplots, the IQR rule, z-scores and scatterplots. In this task, a boxplot and IQR rule are used for `Fare`.

5. **Why is preprocessing important in ML?**  
   It handles missing/inconsistent data, converts categories into usable values, puts features on comparable scales and can reduce the effect of unusual observations. This helps models learn from better-prepared data.

6. **What is one-hot encoding vs label encoding?**  
   Label encoding assigns a number to each category (for example, male=0 and female=1). One-hot encoding creates a separate 0/1 column for each category, avoiding an artificial numeric order between nominal categories.

7. **How do you handle data imbalance?**  
   First check the target-class distribution. Possible methods include class weights, oversampling (such as SMOTE), undersampling, and collecting more examples. Use stratified train/test splitting and suitable metrics such as precision, recall, F1-score and PR-AUC.

8. **Can preprocessing affect model accuracy?**  
   Yes. Appropriate preprocessing can improve model performance and stability. Poor choices, such as removing useful information or scaling before the train/test split, can reduce performance or cause data leakage.
