
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="EduPro Analytics",
    page_icon="🎓",
    layout="wide"
)

# Dashboard title
st.title("🎓 EduPro Educational Analytics Dashboard")
st.markdown(
    "### Course Demand and Revenue Forecasting"
)
st.write(
    "An analytics dashboard for understanding course enrollment, "
    "revenue trends, and educational performance."
)

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(BASE_DIR, "models")
VISUAL_DIR = os.path.join(BASE_DIR, "visualizations")

# Load trained models
revenue_model = joblib.load(
    os.path.join(MODEL_DIR, "revenue_model.pkl")
)

enrollment_model = joblib.load(
    os.path.join(MODEL_DIR, "enrollment_model.pkl")
)

preprocessor = joblib.load(
    os.path.join(MODEL_DIR, "preprocessor.pkl")
)

# Sidebar
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Dashboard Section",
    [
        "Overview",
        "Revenue Analysis",
        "Enrollment Analysis",
        "Prediction",
        "Model Insights"
    ]
)

# Overview page
if page == "Overview":

    st.subheader("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Courses", "60")
    col2.metric("Total Transactions", "10,000")
    col3.metric("Total Users", "3,000")

    st.info(
        "This dashboard analyzes course demand and revenue "
        "using historical educational transaction data."
    )

    st.subheader("Dashboard Features")

    st.markdown("""
    - Course enrollment analysis
    - Course revenue analysis
    - Monthly performance trends
    - Course category comparison
    - Machine learning model insights
    - Interactive demand and revenue prediction
    """)

# Revenue Analysis
elif page == "Revenue Analysis":

    st.subheader("Course Revenue Analysis")

    image_path = os.path.join(
        VISUAL_DIR,
        "top_10_courses_revenue.png"
    )

    if os.path.exists(image_path):
        st.image(
            image_path,
            caption="Top 10 Courses by Revenue",
            use_container_width=True
        )
    else:
        st.warning("Revenue visualization not found.")

    category_path = os.path.join(
        VISUAL_DIR,
        "revenue_by_category.png"
    )

    if os.path.exists(category_path):
        st.image(
            category_path,
            caption="Revenue by Course Category",
            use_container_width=True
        )

    monthly_path = os.path.join(
        VISUAL_DIR,
        "monthly_revenue_trend.png"
    )

    if os.path.exists(monthly_path):
        st.image(
            monthly_path,
            caption="Monthly Revenue Trend",
            use_container_width=True
        )

# Enrollment Analysis
elif page == "Enrollment Analysis":

    st.subheader("Course Enrollment Analysis")

    enrollment_path = os.path.join(
        VISUAL_DIR,
        "top_10_courses_enrollment.png"
    )

    if os.path.exists(enrollment_path):
        st.image(
            enrollment_path,
            caption="Top 10 Courses by Enrollment",
            use_container_width=True
        )

    monthly_path = os.path.join(
        VISUAL_DIR,
        "monthly_enrollment_trend.png"
    )

    if os.path.exists(monthly_path):
        st.image(
            monthly_path,
            caption="Monthly Enrollment Trend",
            use_container_width=True
        )


# Interactive Prediction
elif page == "Prediction":

    st.subheader("Course Demand and Revenue Prediction")

    st.write(
        "Enter course details to estimate enrollment and revenue."
    )

    with st.form("prediction_form"):

        category = st.selectbox(
            "Course Category",
            [
                "Artificial Intelligence",
                "Business",
                "Cybersecurity",
                "Data Science",
                "Design",
                "Digital Marketing",
                "Finance",
                "Machine Learning",
                "Marketing",
                "Programming",
                "Project Management",
                "Web Development"
            ]
        )

        course_type = st.selectbox(
            "Course Type",
            ["Free", "Paid"]
        )

        course_level = st.selectbox(
            "Course Level",
            ["Beginner", "Intermediate", "Advanced"]
        )

        course_price = st.number_input(
            "Course Price",
            min_value=0.0,
            value=1000.0
        )

        course_duration = st.number_input(
            "Course Duration",
            min_value=1.0,
            value=30.0
        )

        course_rating = st.slider(
            "Course Rating",
            min_value=1.0,
            max_value=5.0,
            value=4.0,
            step=0.1
        )

        month_number = st.selectbox(
            "Forecast Month",
            list(range(1, 13)),
            index=0
        )

        predict_button = st.form_submit_button(
            "Generate Prediction"
        )

    if predict_button:

        input_data = pd.DataFrame([{
            "CourseCategory": category,
            "CourseType": course_type,
            "CourseLevel": course_level,
            "CoursePrice": course_price,
            "CourseDuration": course_duration,
            "CourseRating": course_rating,
            "Month_Number": month_number
        }])

        transformed_data = preprocessor.transform(input_data)

        predicted_revenue = revenue_model.predict(
            transformed_data
        )[0]

        predicted_enrollment = enrollment_model.predict(
            transformed_data
        )[0]

        st.subheader("Prediction Results")

        col1, col2 = st.columns(2)

        col1.metric(
            "Predicted Revenue",
            f"₹{max(0, predicted_revenue):,.2f}"
        )

        col2.metric(
            "Predicted Enrollment",
            f"{max(0, predicted_enrollment):.0f} students"
        )

        st.warning(
            "Enrollment predictions are experimental because "
            "the current enrollment model has limited predictive reliability."
        )

# Model Insights
elif page == "Model Insights":

    st.subheader("Machine Learning Feature Importance")

    revenue_path = os.path.join(
        VISUAL_DIR,
        "revenue_feature_importance.png"
    )

    enrollment_path = os.path.join(
        VISUAL_DIR,
        "enrollment_feature_importance.png"
    )

    if os.path.exists(revenue_path):
        st.image(
            revenue_path,
            caption="Revenue Model Feature Importance",
            use_container_width=True
        )

    if os.path.exists(enrollment_path):
        st.image(
            enrollment_path,
            caption="Enrollment Model Feature Importance",
            use_container_width=True
        )

    st.warning(
        "The enrollment model currently has limited predictive "
        "reliability. Its predictions are experimental."
    )

    st.write(
        "The revenue model achieved an R² score of approximately "
        "0.926 on the held-out test data."
    )

st.sidebar.markdown("---")
st.sidebar.caption("EduPro Educational Analytics | 2026")
