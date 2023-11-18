# -*- coding: utf-8 -*-
"""
Created on Wed Jul  5 10:52:23 2023

@author: lEO
"""
# Importing the Libraries
import numpy as np
import pandas as pd
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
import math
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.preprocessing import PolynomialFeatures
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, RFE, f_regression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor, BernoulliRBM
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB, BernoulliNB
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Dealing with warnings and importing the dataset
warnings.filterwarnings('ignore')
data = pd.read_csv('C:/Users/lEO/Desktop/Dataset/Kaggle Datasets/ds_salaries.csv')
dataset = pd.read_csv('C:/Users/lEO/Desktop/Dataset/Kaggle Datasets/ds_salaries.csv')

# EDA
dataset["remote_ratio"] = dataset["remote_ratio"].replace({100: "Remote", 50: "Hybrid", 0: "Remote"})
dataset["work_year"] = dataset["work_year"].replace({2023: "2023", 2022: "2022", 2021: "2021", 2020: "2020"})

# Data Transformation
dataset = dataset.drop(['salary', 'salary_currency'], axis = 1)

# Other Datasets 
dataset_principal_data_scientist = dataset.loc[dataset.job_title == "Principal Data Scientist"]
dataset_ml_engineer = dataset.loc[dataset.job_title == "ML Engineer"]
dataset_data_scientist = dataset.loc[dataset.job_title == "Data Scientist"]
dataset_applied_scientist = dataset.loc[dataset.job_title == "Applied Scientist"]
dataset_computer_vision_researcher_3D = dataset.loc[dataset.job_title == "3D Computer Vision Researcher"]
dataset_ai_developer = dataset.loc[dataset.job_title == "AI Developer"]
dataset_ai_programmer = dataset.loc[dataset.job_title == "AI Programmer"]
dataset_ai_scientist = dataset.loc[dataset.job_title == "AI Scientist"]
dataset_analytics_engineer = dataset.loc[dataset.job_title == "Analytics Engineer"]
dataset_applied_data_scientist = dataset.loc[dataset.job_title == "Applied Data Scientist"]
dataset_applied_ml_engineer = dataset.loc[dataset.job_title == "Applied Machine Learning Engineer"]
dataset_applied_ml_scientist = dataset.loc[dataset.job_title == "Applied Machine Learning Scientist"]
dataset_autonomous_vehicle_technician = dataset.loc[dataset.job_title == "Autonomous Vehicle Technician"]
dataset_azure_data_engineer = dataset.loc[dataset.job_title == "Azure Data Engineer"]
dataset_bi_analyst = dataset.loc[dataset.job_title == "BI Analyst"]
dataset_bi_data_analyst = dataset.loc[dataset.job_title == "BI Data Analyst"]
dataset_bi_data_engineer = dataset.loc[dataset.job_title == "BI Data Engineer"]
dataset_bi_developer = dataset.loc[dataset.job_title == "BI Developer"]
dataset_big_data_architect = dataset.loc[dataset.job_title == "Big Data Architect"]
dataset_big_data_engineer = dataset.loc[dataset.job_title == "Big Data Engineer"]
dataset_business_data_analyst = dataset.loc[dataset.job_title == "Business Data Analyst"]
dataset_business_intelligence_engineer = dataset.loc[dataset.job_title == "Business Intelligence Engineer"]
dataset_cloud_data_architect = dataset.loc[dataset.job_title == "Cloud Data Architect"]
dataset_cloud_data_engineer = dataset.loc[dataset.job_title == "Cloud Data Engineer"]
dataset_cloud_database_engineer = dataset.loc[dataset.job_title == "Cloud Database Engineer"]
dataset_compliance_data_analyst = dataset.loc[dataset.job_title == "Compliance Data Analyst"]
dataset_computer_vision_engineer = dataset.loc[dataset.job_title == "Computer Vision Engineer"]
dataset_computer_vision_software_engineer = dataset.loc[dataset.job_title == "Computer Vision Software Engineer"]
dataset_data_analyst = dataset.loc[dataset.job_title == "Data Analyst"]
dataset_data_analytics_consultant = dataset.loc[dataset.job_title == "Data Analytics Consultant"]
dataset_data_analytics_engineer = dataset.loc[dataset.job_title == "Data Analytics Engineer"]
dataset_data_analytics_lead = dataset.loc[dataset.job_title == "Data Analytics Lead"]
dataset_data_analytics_manager = dataset.loc[dataset.job_title == "Data Analytics Manager"]
dataset_data_analytics_specialist = dataset.loc[dataset.job_title == "Data Analytics Specialist"]
dataset_data_architect = dataset.loc[dataset.job_title == "Data Architect"]
dataset_data_devops_engineer = dataset.loc[dataset.job_title == "Data DevOps Engineer"]
dataset_data_engineer = dataset.loc[dataset.job_title == "Data Engineer"]
dataset_data_infrastructure_engineer = dataset.loc[dataset.job_title == "Data Infrastructure Engineer"]
dataset_data_lead = dataset.loc[dataset.job_title == "Data Lead"]
dataset_data_management_specialist = dataset.loc[dataset.job_title == "Data Management Specialist"]
dataset_data_manager = dataset.loc[dataset.job_title == "Data Manager"]
dataset_data_modeler = dataset.loc[dataset.job_title == "Data Modeler"]
dataset_data_operations_analyst = dataset.loc[dataset.job_title == "Data Operations Analyst"]
dataset_data_operations_engineer = dataset.loc[dataset.job_title == "Data Operations Engineer"]
dataset_data_quality_analyst = dataset.loc[dataset.job_title == "Data Quality Analyst"]
dataset_data_science_consultant = dataset.loc[dataset.job_title == "Data Science Consultant"]
dataset_data_science_engineer = dataset.loc[dataset.job_title == "Data Science Engineer"]
dataset_data_science_lead = dataset.loc[dataset.job_title == "Data Science Lead"]
dataset_data_science_manager = dataset.loc[dataset.job_title == "Data Science Manager"]
dataset_data_science_tech_lead = dataset.loc[dataset.job_title == "Data Science Tech Lead"]
dataset_data_scientist_lead = dataset.loc[dataset.job_title == "Data Scientist Lead"]
dataset_data_specialist = dataset.loc[dataset.job_title == "Data Specialist"]
dataset_data_strategist = dataset.loc[dataset.job_title == "Data Strategist"]
dataset_deep_learning_engineer = dataset.loc[dataset.job_title == "Deep Learning Engineer"]
dataset_deep_learning_researcher = dataset.loc[dataset.job_title == "Deep Learning Researcher"]
dataset_director_of_data_science = dataset.loc[dataset.job_title == "Director of Data Science"]
dataset_etl_developer = dataset.loc[dataset.job_title == "ETL Developer"]
dataset_finance_data_analyst = dataset.loc[dataset.job_title == "Finance Data Analyst"]
dataset_head_of_data = dataset.loc[dataset.job_title == "Head of Data"]
dataset_head_of_data_science = dataset.loc[dataset.job_title == "Head of Data Science"]
dataset_head_of_machine_learning = dataset.loc[dataset.job_title == "Head of Machine Learning"]
dataset_insight_analyst = dataset.loc[dataset.job_title == "Insight Analyst"]
dataset_lead_data_analyst = dataset.loc[dataset.job_title == "Lead Data Analyst"]
dataset_lead_data_engineer = dataset.loc[dataset.job_title == "Lead Data Engineer"]
dataset_lead_data_scientist = dataset.loc[dataset.job_title == "Lead Data Scientist"]
dataset_lead_machine_learning_engineer = dataset.loc[dataset.job_title == "Lead Machine Learning Engineer"]
dataset_mlops_engineer = dataset.loc[dataset.job_title == "MLOps Engineer"]
dataset_machine_learning_developer = dataset.loc[dataset.job_title == "Machine Learning Developer"]
dataset_machine_learning_engineer = dataset.loc[dataset.job_title == "Machine Learning Engineer"]
dataset_machine_learning_infrastructure_engineer = dataset.loc[dataset.job_title == "Machine Learning Infrastructure Engineer"]
dataset_machine_learning_manager = dataset.loc[dataset.job_title == "Machine Learning Manager"]
dataset_machine_learning_research_engineer = dataset.loc[dataset.job_title == "Machine Learning Research Engineer"]
dataset_machine_learning_researcher = dataset.loc[dataset.job_title == "Machine Learning Researcher"]
dataset_machine_learning_scientist = dataset.loc[dataset.job_title == "Machine Learning Scientist"]
dataset_machine_learning_software_engineer = dataset.loc[dataset.job_title == "Machine Learning Software Engineer"]
dataset_manager_data_management = dataset.loc[dataset.job_title == "Manager Data Management"]
dataset_marketing_data_analyst = dataset.loc[dataset.job_title == "Marketing Data Analyst"]
dataset_marketing_data_engineer = dataset.loc[dataset.job_title == "Marketing Data Engineer"]
dataset_nlp_engineer = dataset.loc[dataset.job_title == "NLP Engineer"]
dataset_powerbi_developer = dataset.loc[dataset.job_title == "Power BI Developer"]
dataset_principal_data_analyst = dataset.loc[dataset.job_title == "Principal Data Analyst"]
dataset_principal_data_architect = dataset.loc[dataset.job_title == "Principal Data Architect"]
dataset_principal_data_engineer = dataset.loc[dataset.job_title == "Principal Data Engineer"]
dataset_principal_data_scientist = dataset.loc[dataset.job_title == "Principal Data Scientist"]
dataset_principal_machine_learning_engineer = dataset.loc[dataset.job_title == "Principal Machine Learning Engineer"]
dataset_product_data_analyst = dataset.loc[dataset.job_title == "Product Data Analyst"]
dataset_product_data_scientist = dataset.loc[dataset.job_title == "Product Data Scientist"]
dataset_research_engineer = dataset.loc[dataset.job_title == "Research Engineer"]
dataset_research_scientist = dataset.loc[dataset.job_title == "Research Scientist"]
dataset_software_data_engineer = dataset.loc[dataset.job_title == "Software Data Engineer"]
dataset_staff_data_analyst = dataset.loc[dataset.job_title == "Staff Data Analyst"]
dataset_staff_data_scientist = dataset.loc[dataset.job_title == "Staff Data Scientist"]

dataset_avg_salaries = dataset.groupby("job_title").mean()


# Data Exploration
dataset.info()
eda_head = dataset.head()
eda_tail = dataset.tail()
eda_descriptive_statistics = dataset.describe()
eda_more_desc_statistics = dataset.describe(include = 'all')
eda_check_null = dataset.isnull().sum()
eda_total_null = dataset.isnull().sum().sum()
eda_distinct_count = dataset.nunique()
eda_correlation_matrix = dataset.corr()
# (2)
eda_histogram = dataset.hist(bins = 10, figsize = (15, 10))
eda_heatmap = sns.heatmap(eda_correlation_matrix, annot = True, cmap = 'coolwarm')