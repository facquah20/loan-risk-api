import unittest

from app.main import LoanApplication, clean_application, load_model


class LoanRiskModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.application = LoanApplication(
            age=35,
            gender="F",
            marital_status="married",
            dependents=2,
            education="bachelors",
            employment_status="self employed",
            years_employed=5,
            region="western region",
            monthly_income_ghs=6500,
            loan_purpose="business",
            loan_amount_ghs=20000,
            loan_term_months=24,
            interest_rate_pct=12.5,
            credit_score=680,
            previous_loans=2,
            late_payments_12m=1,
            existing_debt_ghs=1200,
            has_collateral="y",
            owns_home="no",
            savings_balance_ghs=4000,
            application_channel="mobile",
            application_date="2025-03-14",
        )

    def test_cleaning_matches_model_feature_schema_and_aliases(self) -> None:
        features = clean_application(self.application)

        self.assertEqual(features.shape, (1, 23))
        self.assertEqual(features.loc[0, "gender"], "female")
        self.assertEqual(features.loc[0, "education"], "bachelor")
        self.assertEqual(features.loc[0, "employment_status"], "self-employed")
        self.assertEqual(features.loc[0, "region"], "western")
        self.assertEqual(features.loc[0, "has_collateral"], "yes")
        self.assertEqual(features.loc[0, "application_channel"], "mobile app")
        self.assertEqual(features.loc[0, "application_year"], 2025)
        self.assertEqual(features.loc[0, "application_month"], 3)

    def test_selected_pipeline_returns_valid_default_probability(self) -> None:
        model = load_model()
        features = clean_application(self.application)

        prediction = int(model.predict(features)[0])
        probability = float(model.predict_proba(features)[0][list(model.classes_).index(1)])

        self.assertIn(prediction, (0, 1))
        self.assertGreaterEqual(probability, 0)
        self.assertLessEqual(probability, 1)


if __name__ == "__main__":
    unittest.main()
