#!/usr/bin/env python3
"""
Demo script for SmartSQL Enhanced Features

This script demonstrates the key features of the enhanced SmartSQL platform:
1. Natural Language Query Processing
2. Schema Inference
3. Data Visualization
4. Clinical Trial Data Analysis
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
import os

# Add current directory to path to import our modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def create_sample_clinical_data():
    """Create sample clinical trial data for demonstration."""
    np.random.seed(42)
    
    # Patient demographics
    n_patients = 100
    patient_data = pd.DataFrame({
        'subject_id': [f'P{i:03d}' for i in range(1, n_patients + 1)],
        'age': np.random.normal(55, 15, n_patients).astype(int),
        'sex': np.random.choice(['M', 'F'], n_patients),
        'race': np.random.choice(['White', 'Black', 'Asian', 'Other'], n_patients, p=[0.6, 0.2, 0.15, 0.05]),
        'treatment_group': np.random.choice(['Placebo', 'Treatment A', 'Treatment B'], n_patients),
        'baseline_date': pd.date_range('2023-01-01', periods=n_patients, freq='D'),
        'randomization_date': pd.date_range('2023-01-15', periods=n_patients, freq='D')
    })
    
    # Adverse events
    ae_data = []
    ae_terms = ['Headache', 'Nausea', 'Fatigue', 'Dizziness', 'Rash', 'Fever', 'Cough', 'Diarrhea']
    
    for i in range(1, n_patients + 1):
        n_ae = np.random.poisson(2)  # Average 2 adverse events per patient
        for j in range(n_ae):
            ae_data.append({
                'subject_id': f'P{i:03d}',
                'ae_term': np.random.choice(ae_terms),
                'ae_grade': np.random.choice([1, 2, 3, 4, 5], p=[0.4, 0.3, 0.2, 0.08, 0.02]),
                'ae_date': pd.date_range('2023-02-01', periods=1, freq='D')[0] + timedelta(days=np.random.randint(0, 100)),
                'ae_serious': np.random.choice(['Y', 'N'], p=[0.1, 0.9]),
                'ae_related': np.random.choice(['Related', 'Unrelated', 'Possibly Related'], p=[0.3, 0.5, 0.2])
            })
    
    ae_df = pd.DataFrame(ae_data)
    
    # Laboratory data
    lab_data = []
    lab_params = ['ALT', 'AST', 'Bilirubin', 'Creatinine', 'WBC', 'RBC', 'Hemoglobin']
    
    for i in range(1, n_patients + 1):
        for visit in range(1, 5):  # 4 visits
            for param in lab_params:
                # Generate realistic lab values with some variation
                if param in ['ALT', 'AST']:
                    base_value = np.random.normal(25, 10)
                elif param == 'Bilirubin':
                    base_value = np.random.normal(0.8, 0.3)
                elif param == 'Creatinine':
                    base_value = np.random.normal(1.0, 0.3)
                elif param == 'WBC':
                    base_value = np.random.normal(7.0, 2.0)
                elif param == 'RBC':
                    base_value = np.random.normal(4.5, 0.5)
                elif param == 'Hemoglobin':
                    base_value = np.random.normal(14.0, 1.5)
                
                lab_data.append({
                    'subject_id': f'P{i:03d}',
                    'visit': visit,
                    'lab_param': param,
                    'lab_value': max(0, base_value + np.random.normal(0, base_value * 0.1)),
                    'lab_date': pd.date_range('2023-02-01', periods=1, freq='D')[0] + timedelta(days=visit * 30)
                })
    
    lab_df = pd.DataFrame(lab_data)
    
    return {
        'patients': patient_data,
        'adverse_events': ae_df,
        'laboratory': lab_df
    }

def demo_schema_inference():
    """Demonstrate schema inference capabilities."""
    print("🔍 Schema Inference Demo")
    print("=" * 50)
    
    try:
        from schema_inference import SchemaInferenceEngine
        
        # Create sample data
        data = create_sample_clinical_data()
        
        # Initialize inference engine
        engine = SchemaInferenceEngine()
        
        # Analyze each dataset
        for table_name, df in data.items():
            print(f"\n📊 Analyzing {table_name.upper()}")
            print(f"Shape: {df.shape}")
            
            schema_info = engine.analyze_schema(df, table_name)
            
            print(f"Data Quality Score: {schema_info.data_quality_score:.2f}")
            print(f"Clinical Indicators: {schema_info.clinical_trial_indicators}")
            
            print("\nColumn Analysis:")
            for col_name, col_info in schema_info.columns.items():
                print(f"  {col_name}: {col_info.dtype.value} ({col_info.null_percentage:.1f}% null)")
                if col_info.clinical_context:
                    print(f"    Clinical Context: {col_info.clinical_context}")
                if col_info.data_quality_issues:
                    print(f"    Issues: {', '.join(col_info.data_quality_issues)}")
            
            if schema_info.recommendations:
                print(f"\nRecommendations: {', '.join(schema_info.recommendations[:3])}")
    
    except ImportError as e:
        print(f"Schema inference module not available: {e}")

def demo_nl_query_processing():
    """Demonstrate natural language query processing."""
    print("\n🗣️ Natural Language Query Processing Demo")
    print("=" * 50)
    
    try:
        from nl_query_processor import NaturalLanguageQueryProcessor, DataSource
        
        # Create sample schema info
        data = create_sample_clinical_data()
        sample_schema = {}
        
        for table_name, df in data.items():
            sample_schema[table_name] = {
                'columns': {col: {'dtype': str(df[col].dtype)} for col in df.columns}
            }
        
        # Initialize processor
        processor = NaturalLanguageQueryProcessor()
        
        # Test queries
        test_queries = [
            "Show me patients over 65 years old",
            "What are the most common adverse events?",
            "Compare treatment response rates between groups",
            "Show me the trend in laboratory values over time",
            "Find patients with missing baseline data"
        ]
        
        for query in test_queries:
            print(f"\n🔍 Query: {query}")
            result = processor.process_query(query, sample_schema, DataSource.SQL)
            
            print(f"SQL Query: {result.sql_query}")
            print(f"Confidence: {result.confidence:.2f}")
            print(f"Visualization: {result.suggested_visualization}")
            print(f"Requirements: {', '.join(result.data_requirements[:3])}")
    
    except ImportError as e:
        print(f"NL query processing module not available: {e}")

def demo_visualization():
    """Demonstrate visualization capabilities."""
    print("\n📊 Visualization Demo")
    print("=" * 50)
    
    try:
        from visualization_engine import VisualizationEngine, VisualizationConfig, ChartType
        
        # Create sample data
        data = create_sample_clinical_data()
        
        # Initialize visualization engine
        engine = VisualizationEngine()
        
        # Test with patient data
        patient_data = data['patients']
        print(f"Analyzing patient data: {patient_data.shape}")
        
        # Auto-recommend visualization
        config = engine.auto_recommend_visualization(patient_data, "Patient demographics analysis")
        print(f"Recommended chart type: {config.chart_type.value}")
        print(f"Title: {config.title}")
        print(f"X-axis: {config.x_axis}")
        print(f"Y-axis: {config.y_axis}")
        
        # Create visualization
        fig = engine.create_visualization(patient_data, config)
        print(f"Created {config.chart_type.value} chart successfully")
        
        # Test clinical-specific visualization
        from visualization_engine import ClinicalVisualizationConfig, ClinicalChartType
        
        clinical_config = ClinicalVisualizationConfig(
            chart_type=ChartType.LINE,
            clinical_chart_type=ClinicalChartType.KAPLAN_MEIER,
            title="Kaplan-Meier Survival Analysis",
            treatment_groups=['Placebo', 'Treatment A', 'Treatment B'],
            width=800,
            height=600
        )
        
        clinical_fig = engine.create_clinical_visualization(patient_data, clinical_config)
        print("Created Kaplan-Meier plot successfully")
    
    except ImportError as e:
        print(f"Visualization module not available: {e}")

def demo_data_analysis():
    """Demonstrate data analysis capabilities."""
    print("\n📈 Data Analysis Demo")
    print("=" * 50)
    
    # Create sample data
    data = create_sample_clinical_data()
    
    # Basic analysis
    patients = data['patients']
    adverse_events = data['adverse_events']
    laboratory = data['laboratory']
    
    print(f"Dataset Overview:")
    print(f"  Patients: {len(patients)}")
    print(f"  Adverse Events: {len(adverse_events)}")
    print(f"  Laboratory Records: {len(laboratory)}")
    
    # Patient demographics
    print(f"\nPatient Demographics:")
    print(f"  Average Age: {patients['age'].mean():.1f} years")
    print(f"  Gender Distribution: {patients['sex'].value_counts().to_dict()}")
    print(f"  Treatment Groups: {patients['treatment_group'].value_counts().to_dict()}")
    
    # Adverse events analysis
    print(f"\nAdverse Events Analysis:")
    print(f"  Most Common AEs: {adverse_events['ae_term'].value_counts().head(3).to_dict()}")
    print(f"  Grade Distribution: {adverse_events['ae_grade'].value_counts().to_dict()}")
    print(f"  Serious AEs: {adverse_events['ae_serious'].value_counts().to_dict()}")
    
    # Laboratory analysis
    print(f"\nLaboratory Analysis:")
    lab_summary = laboratory.groupby('lab_param')['lab_value'].agg(['mean', 'std']).round(2)
    print(f"  Lab Parameter Summary:")
    for param, stats in lab_summary.iterrows():
        print(f"    {param}: {stats['mean']:.2f} ± {stats['std']:.2f}")

def main():
    """Run all demonstrations."""
    print("🔬 SmartSQL Enhanced Features Demo")
    print("=" * 60)
    
    # Run demonstrations
    demo_data_analysis()
    demo_schema_inference()
    demo_nl_query_processing()
    demo_visualization()
    
    print("\n✅ Demo completed successfully!")
    print("\nTo run the full application:")
    print("  streamlit run frontend_enhanced.py")

if __name__ == "__main__":
    main()
