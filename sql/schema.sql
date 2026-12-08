-- FinTech churn - MySQL schema (executed by churn/db.py; statements separated by semicolons).

CREATE TABLE IF NOT EXISTS customers_clean (
    customer_id             BIGINT PRIMARY KEY,
    age                     SMALLINT,
    region                  VARCHAR(20),
    employment_type         VARCHAR(30),
    annual_income_inr       DOUBLE,
    account_tenure_months   SMALLINT,
    app_plan                VARCHAR(20),
    risk_segment            VARCHAR(20),
    monthly_transactions    INT,
    monthly_spend_inr       DOUBLE,
    average_balance_inr     DOUBLE,
    failed_payments_6m      INT,
    support_tickets_6m      INT,
    days_since_last_login   INT,
    has_savings_goal        TINYINT,
    auto_save_enabled       TINYINT,
    churn_90d               TINYINT,
    INDEX idx_churn (churn_90d),
    INDEX idx_plan_region (app_plan, region)
);

CREATE TABLE IF NOT EXISTS churn_risk_report (
    customer_id             BIGINT PRIMARY KEY,
    churn_probability       DOUBLE,
    predicted_churn         TINYINT,
    risk_category           VARCHAR(10),
    dataset_split           VARCHAR(10),
    actual_churn_90d        TINYINT,
    age                     SMALLINT,
    region                  VARCHAR(20),
    employment_type         VARCHAR(30),
    app_plan                VARCHAR(20),
    risk_segment            VARCHAR(20),
    monthly_transactions    INT,
    average_balance_inr     DOUBLE,
    days_since_last_login   INT,
    failed_payments_6m      INT,
    support_tickets_6m      INT,
    has_savings_goal        TINYINT,
    auto_save_enabled       TINYINT,
    INDEX idx_risk (risk_category)
);

TRUNCATE TABLE customers_clean;

TRUNCATE TABLE churn_risk_report
