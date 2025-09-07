"""
Enhanced Schema Inference Module for SmartSQL

This module provides comprehensive schema analysis capabilities including:
- Automated data type detection
- Relationship inference
- Data quality assessment
- Clinical trial specific analysis
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
from datetime import datetime
import re
from dataclasses import dataclass
from enum import Enum

class DataType(Enum):
    """Enhanced data type classification."""
    INTEGER = "integer"
    FLOAT = "float"
    STRING = "string"
    CATEGORICAL = "categorical"
    BOOLEAN = "boolean"
    DATETIME = "datetime"
    DATE = "date"
    TIME = "time"
    IDENTIFIER = "identifier"
    TEXT = "text"
    UNKNOWN = "unknown"

@dataclass
class ColumnInfo:
    """Comprehensive column information."""
    name: str
    dtype: DataType
    pandas_dtype: str
    null_count: int
    null_percentage: float
    unique_count: int
    unique_percentage: float
    sample_values: List[Any]
    statistics: Dict[str, Any]
    data_quality_issues: List[str]
    clinical_context: Optional[str] = None

@dataclass
class Relationship:
    """Table relationship information."""
    table1: str
    table2: str
    column1: str
    column2: str
    relationship_type: str  # "one_to_one", "one_to_many", "many_to_many"
    confidence: float
    overlap_percentage: float

@dataclass
class SchemaInfo:
    """Complete schema information for a dataset."""
    table_name: str
    shape: Tuple[int, int]
    columns: Dict[str, ColumnInfo]
    relationships: List[Relationship]
    data_quality_score: float
    clinical_trial_indicators: List[str]
    recommendations: List[str]

class SchemaInferenceEngine:
    """Enhanced schema inference engine with clinical trial specialization."""
    
    def __init__(self):
        self.clinical_keywords = {
            'patient_id': ['subject_id', 'patient_id', 'subjid', 'usubjid', 'id'],
            'visit': ['visit', 'visitnum', 'visit_name', 'visit_date'],
            'treatment': ['treatment', 'arm', 'group', 'trt', 'therapy'],
            'adverse_event': ['ae', 'adverse', 'event', 'aeterm', 'aeseq'],
            'laboratory': ['lab', 'laboratory', 'lb', 'lborres', 'lbstat'],
            'vital_signs': ['vital', 'vs', 'vsorres', 'vsstat'],
            'demographics': ['age', 'sex', 'race', 'ethnicity', 'demog'],
            'efficacy': ['efficacy', 'efficacy', 'response', 'outcome'],
            'safety': ['safety', 'sae', 'serious', 'related']
        }
        
        self.data_quality_thresholds = {
            'high_missing_threshold': 0.1,  # 10%
            'very_high_missing_threshold': 0.3,  # 30%
            'low_cardinality_threshold': 0.05,  # 5%
            'high_cardinality_threshold': 0.95,  # 95%
        }
    
    def infer_data_type(self, series: pd.Series) -> DataType:
        """Enhanced data type inference with clinical trial context."""
        # Handle nulls
        if series.isnull().all():
            return DataType.UNKNOWN
        
        # Remove nulls for analysis
        non_null_series = series.dropna()
        
        if len(non_null_series) == 0:
            return DataType.UNKNOWN
        
        # Check for boolean
        if self._is_boolean(non_null_series):
            return DataType.BOOLEAN
        
        # Check for datetime
        if self._is_datetime(non_null_series):
            return DataType.DATETIME
        
        # Check for date
        if self._is_date(non_null_series):
            return DataType.DATE
        
        # Check for time
        if self._is_time(non_null_series):
            return DataType.TIME
        
        # Check for numeric
        if pd.api.types.is_numeric_dtype(non_null_series):
            if self._is_integer(non_null_series):
                return DataType.INTEGER
            else:
                return DataType.FLOAT
        
        # Check for identifier
        if self._is_identifier(non_null_series):
            return DataType.IDENTIFIER
        
        # Check for categorical
        if self._is_categorical(non_null_series):
            return DataType.CATEGORICAL
        
        # Check for text
        if self._is_text(non_null_series):
            return DataType.TEXT
        
        # Default to string
        return DataType.STRING
    
    def _is_boolean(self, series: pd.Series) -> bool:
        """Check if series contains boolean values."""
        unique_values = set(str(v).lower() for v in series.unique())
        boolean_sets = [
            {'true', 'false', 't', 'f', '1', '0', 'yes', 'no', 'y', 'n'},
            {'y', 'n'},
            {'yes', 'no'},
            {'true', 'false'},
            {1, 0},
            {True, False}
        ]
        return any(unique_values.issubset(bs) for bs in boolean_sets)
    
    def _is_datetime(self, series: pd.Series) -> bool:
        """Check if series contains datetime values."""
        if pd.api.types.is_datetime64_any_dtype(series):
            return True
        
        # Try to parse as datetime
        try:
            pd.to_datetime(series.head(10), errors='raise')
            return True
        except:
            return False
    
    def _is_date(self, series: pd.Series) -> bool:
        """Check if series contains date values."""
        if pd.api.types.is_datetime64_any_dtype(series):
            return True
        
        # Check for common date patterns
        date_patterns = [
            r'\d{4}-\d{2}-\d{2}',  # YYYY-MM-DD
            r'\d{2}/\d{2}/\d{4}',  # MM/DD/YYYY
            r'\d{2}-\d{2}-\d{4}',  # MM-DD-YYYY
        ]
        
        sample_values = [str(v) for v in series.head(10)]
        for pattern in date_patterns:
            if all(re.match(pattern, val) for val in sample_values if val != 'nan'):
                return True
        
        return False
    
    def _is_time(self, series: pd.Series) -> bool:
        """Check if series contains time values."""
        time_patterns = [
            r'\d{2}:\d{2}:\d{2}',  # HH:MM:SS
            r'\d{2}:\d{2}',        # HH:MM
        ]
        
        sample_values = [str(v) for v in series.head(10)]
        for pattern in time_patterns:
            if all(re.match(pattern, val) for val in sample_values if val != 'nan'):
                return True
        
        return False
    
    def _is_integer(self, series: pd.Series) -> bool:
        """Check if series contains integer values."""
        try:
            return series.astype(int).equals(series)
        except:
            return False
    
    def _is_identifier(self, series: pd.Series) -> bool:
        """Check if series contains identifier values."""
        # Check for common ID patterns
        id_patterns = [
            r'^[A-Z]{2,4}\d{3,6}$',  # ABC123456
            r'^\d{6,10}$',           # 123456789
            r'^[A-Z]\d{4,8}$',       # A1234567
        ]
        
        sample_values = [str(v) for v in series.head(20)]
        pattern_matches = 0
        
        for pattern in id_patterns:
            matches = sum(1 for val in sample_values if re.match(pattern, val))
            if matches / len(sample_values) > 0.7:  # 70% match threshold
                return True
        
        return False
    
    def _is_categorical(self, series: pd.Series) -> bool:
        """Check if series contains categorical values."""
        unique_ratio = series.nunique() / len(series)
        return unique_ratio < 0.1 and series.nunique() < 50  # Less than 10% unique and less than 50 categories
    
    def _is_text(self, series: pd.Series) -> bool:
        """Check if series contains text values."""
        # Check if values are long strings (likely text)
        avg_length = series.astype(str).str.len().mean()
        return avg_length > 50 and series.nunique() / len(series) > 0.8
    
    def analyze_column(self, df: pd.DataFrame, column_name: str) -> ColumnInfo:
        """Comprehensive column analysis."""
        series = df[column_name]
        dtype = self.infer_data_type(series)
        
        # Basic statistics
        null_count = series.isnull().sum()
        null_percentage = (null_count / len(series)) * 100
        unique_count = series.nunique()
        unique_percentage = (unique_count / len(series)) * 100
        
        # Sample values
        sample_values = series.dropna().head(5).tolist()
        
        # Statistics based on data type
        statistics = {}
        if dtype in [DataType.INTEGER, DataType.FLOAT]:
            statistics = {
                'min': series.min(),
                'max': series.max(),
                'mean': series.mean(),
                'median': series.median(),
                'std': series.std(),
                'q25': series.quantile(0.25),
                'q75': series.quantile(0.75)
            }
        elif dtype == DataType.CATEGORICAL:
            value_counts = series.value_counts()
            statistics = {
                'top_values': value_counts.head(10).to_dict(),
                'value_distribution': (value_counts / len(series)).to_dict()
            }
        
        # Data quality issues
        data_quality_issues = []
        if null_percentage > self.data_quality_thresholds['high_missing_threshold'] * 100:
            data_quality_issues.append(f"High missing data: {null_percentage:.1f}%")
        if unique_percentage < self.data_quality_thresholds['low_cardinality_threshold'] * 100:
            data_quality_issues.append(f"Low cardinality: {unique_percentage:.1f}% unique")
        if unique_percentage > self.data_quality_thresholds['high_cardinality_threshold'] * 100:
            data_quality_issues.append(f"High cardinality: {unique_percentage:.1f}% unique")
        
        # Clinical context
        clinical_context = self._identify_clinical_context(column_name, dtype, statistics)
        
        return ColumnInfo(
            name=column_name,
            dtype=dtype,
            pandas_dtype=str(series.dtype),
            null_count=null_count,
            null_percentage=null_percentage,
            unique_count=unique_count,
            unique_percentage=unique_percentage,
            sample_values=sample_values,
            statistics=statistics,
            data_quality_issues=data_quality_issues,
            clinical_context=clinical_context
        )
    
    def _identify_clinical_context(self, column_name: str, dtype: DataType, statistics: Dict) -> Optional[str]:
        """Identify clinical trial context for a column."""
        column_lower = column_name.lower()
        
        for context, keywords in self.clinical_keywords.items():
            if any(keyword in column_lower for keyword in keywords):
                return context
        
        # Additional heuristics
        if 'id' in column_lower and dtype == DataType.IDENTIFIER:
            return 'identifier'
        elif 'date' in column_lower and dtype in [DataType.DATE, DataType.DATETIME]:
            return 'temporal'
        elif 'age' in column_lower and dtype == DataType.INTEGER:
            return 'demographics'
        elif 'score' in column_lower and dtype in [DataType.INTEGER, DataType.FLOAT]:
            return 'assessment'
        
        return None
    
    def infer_relationships(self, datasets: Dict[str, pd.DataFrame]) -> List[Relationship]:
        """Infer relationships between tables."""
        relationships = []
        table_names = list(datasets.keys())
        
        for i, table1 in enumerate(table_names):
            for table2 in table_names[i+1:]:
                df1, df2 = datasets[table1], datasets[table2]
                
                # Find potential relationships
                for col1 in df1.columns:
                    for col2 in df2.columns:
                        if self._columns_related(df1[col1], df2[col2]):
                            relationship_type, confidence, overlap = self._analyze_relationship(
                                df1[col1], df2[col2]
                            )
                            
                            if confidence > 0.5:  # Minimum confidence threshold
                                relationships.append(Relationship(
                                    table1=table1,
                                    table2=table2,
                                    column1=col1,
                                    column2=col2,
                                    relationship_type=relationship_type,
                                    confidence=confidence,
                                    overlap_percentage=overlap
                                ))
        
        return relationships
    
    def _columns_related(self, series1: pd.Series, series2: pd.Series) -> bool:
        """Check if two columns are potentially related."""
        # Same name (case insensitive)
        if series1.name.lower() == series2.name.lower():
            return True
        
        # Similar names
        name1, name2 = series1.name.lower(), series2.name.lower()
        if any(keyword in name1 and keyword in name2 for keyword in ['id', 'key', 'code']):
            return True
        
        # Data type compatibility
        if not self._compatible_types(series1, series2):
            return False
        
        # Value overlap
        non_null1 = set(series1.dropna().astype(str))
        non_null2 = set(series2.dropna().astype(str))
        overlap = len(non_null1.intersection(non_null2))
        
        return overlap > 0 and (overlap / min(len(non_null1), len(non_null2))) > 0.1
    
    def _compatible_types(self, series1: pd.Series, series2: pd.Series) -> bool:
        """Check if two series have compatible types for relationships."""
        type1 = self.infer_data_type(series1)
        type2 = self.infer_data_type(series2)
        
        compatible_pairs = [
            (DataType.INTEGER, DataType.INTEGER),
            (DataType.STRING, DataType.STRING),
            (DataType.IDENTIFIER, DataType.IDENTIFIER),
            (DataType.IDENTIFIER, DataType.INTEGER),
            (DataType.IDENTIFIER, DataType.STRING),
        ]
        
        return (type1, type2) in compatible_pairs or (type2, type1) in compatible_pairs
    
    def _analyze_relationship(self, series1: pd.Series, series2: pd.Series) -> Tuple[str, float, float]:
        """Analyze the type and strength of relationship between two series."""
        non_null1 = set(series1.dropna().astype(str))
        non_null2 = set(series2.dropna().astype(str))
        
        intersection = non_null1.intersection(non_null2)
        union = non_null1.union(non_null2)
        
        overlap_percentage = len(intersection) / len(union) if union else 0
        
        # Determine relationship type
        if len(non_null1) == len(non_null2) == len(intersection):
            relationship_type = "one_to_one"
            confidence = 0.9
        elif len(intersection) == len(non_null1) and len(non_null2) > len(non_null1):
            relationship_type = "one_to_many"
            confidence = 0.8
        elif len(intersection) == len(non_null2) and len(non_null1) > len(non_null2):
            relationship_type = "many_to_one"
            confidence = 0.8
        else:
            relationship_type = "many_to_many"
            confidence = 0.6
        
        # Adjust confidence based on overlap
        confidence *= overlap_percentage
        
        return relationship_type, confidence, overlap_percentage * 100
    
    def calculate_data_quality_score(self, df: pd.DataFrame) -> float:
        """Calculate overall data quality score."""
        total_score = 0
        max_score = 0
        
        for column in df.columns:
            col_info = self.analyze_column(df, column)
            
            # Score based on missing data
            missing_score = max(0, 1 - (col_info.null_percentage / 100))
            total_score += missing_score
            max_score += 1
            
            # Penalty for data quality issues
            if col_info.data_quality_issues:
                total_score -= len(col_info.data_quality_issues) * 0.1
        
        return max(0, min(1, total_score / max_score)) if max_score > 0 else 0
    
    def identify_clinical_trial_indicators(self, df: pd.DataFrame) -> List[str]:
        """Identify indicators that this is clinical trial data."""
        indicators = []
        
        # Check column names
        column_names = [col.lower() for col in df.columns]
        
        clinical_patterns = {
            'patient_data': ['subject', 'patient', 'subjid', 'usubjid'],
            'visit_data': ['visit', 'visitnum', 'visit_date'],
            'treatment_data': ['treatment', 'arm', 'group', 'trt'],
            'adverse_events': ['ae', 'adverse', 'aeterm', 'aeseq'],
            'laboratory_data': ['lab', 'lb', 'lborres', 'lbstat'],
            'vital_signs': ['vital', 'vs', 'vsorres', 'vsstat'],
            'demographics': ['age', 'sex', 'race', 'ethnicity'],
            'efficacy': ['efficacy', 'response', 'outcome'],
            'safety': ['safety', 'sae', 'serious', 'related']
        }
        
        for pattern, keywords in clinical_patterns.items():
            if any(keyword in ' '.join(column_names) for keyword in keywords):
                indicators.append(pattern)
        
        return indicators
    
    def generate_recommendations(self, schema_info: SchemaInfo) -> List[str]:
        """Generate recommendations for data improvement."""
        recommendations = []
        
        # Data quality recommendations
        for col_name, col_info in schema_info.columns.items():
            if col_info.data_quality_issues:
                for issue in col_info.data_quality_issues:
                    if "High missing data" in issue:
                        recommendations.append(f"Consider imputation strategy for {col_name}")
                    elif "Low cardinality" in issue:
                        recommendations.append(f"Review {col_name} for potential data entry errors")
                    elif "High cardinality" in issue:
                        recommendations.append(f"Consider if {col_name} should be an identifier")
        
        # Clinical trial specific recommendations
        if schema_info.clinical_trial_indicators:
            if 'patient_data' in schema_info.clinical_trial_indicators:
                recommendations.append("Ensure patient identifiers are properly anonymized")
            if 'adverse_events' in schema_info.clinical_trial_indicators:
                recommendations.append("Review adverse event coding for consistency")
            if 'laboratory_data' in schema_info.clinical_trial_indicators:
                recommendations.append("Validate laboratory value units and reference ranges")
        
        # Relationship recommendations
        if schema_info.relationships:
            recommendations.append("Consider creating foreign key constraints for identified relationships")
        
        return recommendations
    
    def analyze_schema(self, df: pd.DataFrame, table_name: str) -> SchemaInfo:
        """Comprehensive schema analysis."""
        # Analyze all columns
        columns = {}
        for column_name in df.columns:
            columns[column_name] = self.analyze_column(df, column_name)
        
        # Calculate data quality score
        data_quality_score = self.calculate_data_quality_score(df)
        
        # Identify clinical trial indicators
        clinical_indicators = self.identify_clinical_trial_indicators(df)
        
        # Create schema info
        schema_info = SchemaInfo(
            table_name=table_name,
            shape=df.shape,
            columns=columns,
            relationships=[],  # Will be filled when analyzing multiple tables
            data_quality_score=data_quality_score,
            clinical_trial_indicators=clinical_indicators,
            recommendations=[]
        )
        
        # Generate recommendations
        schema_info.recommendations = self.generate_recommendations(schema_info)
        
        return schema_info
    
    def analyze_multiple_schemas(self, datasets: Dict[str, pd.DataFrame]) -> Dict[str, SchemaInfo]:
        """Analyze multiple datasets and their relationships."""
        schemas = {}
        
        # Analyze individual schemas
        for table_name, df in datasets.items():
            schemas[table_name] = self.analyze_schema(df, table_name)
        
        # Infer relationships
        relationships = self.infer_relationships(datasets)
        
        # Add relationships to schemas
        for relationship in relationships:
            if relationship.table1 in schemas:
                schemas[relationship.table1].relationships.append(relationship)
            if relationship.table2 in schemas:
                schemas[relationship.table2].relationships.append(relationship)
        
        return schemas

# Example usage and testing
if __name__ == "__main__":
    # Create sample data for testing
    sample_data = {
        'patients': pd.DataFrame({
            'subject_id': ['P001', 'P002', 'P003', 'P004', 'P005'],
            'age': [45, 52, 38, 61, 29],
            'sex': ['M', 'F', 'M', 'F', 'M'],
            'treatment': ['A', 'B', 'A', 'B', 'A'],
            'baseline_date': pd.to_datetime(['2023-01-01', '2023-01-02', '2023-01-03', '2023-01-04', '2023-01-05'])
        }),
        'adverse_events': pd.DataFrame({
            'subject_id': ['P001', 'P001', 'P002', 'P003', 'P004'],
            'ae_term': ['Headache', 'Nausea', 'Fatigue', 'Headache', 'Dizziness'],
            'ae_grade': [1, 2, 1, 1, 2],
            'ae_date': pd.to_datetime(['2023-01-15', '2023-01-20', '2023-01-18', '2023-01-22', '2023-01-25'])
        })
    }
    
    # Initialize inference engine
    engine = SchemaInferenceEngine()
    
    # Analyze schemas
    schemas = engine.analyze_multiple_schemas(sample_data)
    
    # Print results
    for table_name, schema in schemas.items():
        print(f"\n=== {table_name.upper()} ===")
        print(f"Shape: {schema.shape}")
        print(f"Data Quality Score: {schema.data_quality_score:.2f}")
        print(f"Clinical Indicators: {schema.clinical_trial_indicators}")
        print(f"Recommendations: {schema.recommendations}")
        
        print("\nColumns:")
        for col_name, col_info in schema.columns.items():
            print(f"  {col_name}: {col_info.dtype.value} ({col_info.null_percentage:.1f}% null)")
            if col_info.clinical_context:
                print(f"    Clinical Context: {col_info.clinical_context}")
        
        if schema.relationships:
            print("\nRelationships:")
            for rel in schema.relationships:
                print(f"  {rel.table1}.{rel.column1} -> {rel.table2}.{rel.column2} ({rel.relationship_type}, {rel.confidence:.2f})")
