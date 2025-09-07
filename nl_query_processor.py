"""
Natural Language Query Processing Module for SmartSQL

This module provides advanced natural language to SQL/Python conversion capabilities
with specialized support for clinical trial data analysis.
"""

import re
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass
from enum import Enum
import json
from datetime import datetime, timedelta

class QueryType(Enum):
    """Types of queries that can be processed."""
    SELECT = "select"
    AGGREGATE = "aggregate"
    FILTER = "filter"
    JOIN = "join"
    TIME_SERIES = "time_series"
    STATISTICAL = "statistical"
    COMPARISON = "comparison"
    TREND = "trend"
    DISTRIBUTION = "distribution"
    CORRELATION = "correlation"

class DataSource(Enum):
    """Supported data sources."""
    SQL = "sql"
    PANDAS = "pandas"
    NUMPY = "numpy"

@dataclass
class QueryIntent:
    """Structured representation of query intent."""
    query_type: QueryType
    data_source: DataSource
    tables: List[str]
    columns: List[str]
    filters: List[Dict[str, Any]]
    aggregations: List[Dict[str, Any]]
    groupings: List[str]
    orderings: List[Dict[str, str]]
    time_analysis: Optional[Dict[str, Any]] = None
    statistical_analysis: Optional[Dict[str, Any]] = None
    visualization_hint: Optional[str] = None

@dataclass
class QueryResult:
    """Result of query processing."""
    sql_query: Optional[str] = None
    python_code: Optional[str] = None
    explanation: str = ""
    confidence: float = 0.0
    suggested_visualization: Optional[str] = None
    data_requirements: List[str] = None

class NaturalLanguageQueryProcessor:
    """Advanced natural language query processor with clinical trial specialization."""
    
    def __init__(self):
        self.clinical_patterns = {
            'patient_queries': [
                r'patients?\s+(?:with|having|who\s+have)',
                r'subjects?\s+(?:with|having|who\s+have)',
                r'how\s+many\s+patients?',
                r'number\s+of\s+patients?',
                r'patient\s+count',
                r'subject\s+count'
            ],
            'adverse_event_queries': [
                r'adverse\s+events?',
                r'side\s+effects?',
                r'ae\s+',
                r'safety\s+events?',
                r'most\s+common\s+(?:ae|adverse\s+event)',
                r'frequency\s+of\s+(?:ae|adverse\s+event)'
            ],
            'treatment_queries': [
                r'treatment\s+group',
                r'arm\s+',
                r'therapy\s+',
                r'drug\s+',
                r'medication\s+',
                r'by\s+treatment',
                r'between\s+treatments?'
            ],
            'laboratory_queries': [
                r'lab\s+values?',
                r'laboratory\s+',
                r'blood\s+',
                r'biomarker\s+',
                r'lab\s+results?',
                r'laboratory\s+results?'
            ],
            'demographic_queries': [
                r'age\s+',
                r'gender\s+',
                r'sex\s+',
                r'race\s+',
                r'ethnicity\s+',
                r'demographics?'
            ],
            'time_queries': [
                r'over\s+time',
                r'trend\s+',
                r'change\s+',
                r'progression\s+',
                r'baseline\s+',
                r'follow\s+up',
                r'visit\s+'
            ],
            'statistical_queries': [
                r'average\s+',
                r'mean\s+',
                r'median\s+',
                r'standard\s+deviation',
                r'correlation\s+',
                r'significance\s+',
                r'p\s+value',
                r'confidence\s+interval'
            ]
        }
        
        self.aggregation_keywords = {
            'count': ['count', 'number', 'how many', 'total'],
            'sum': ['sum', 'total', 'add up'],
            'average': ['average', 'mean', 'avg'],
            'median': ['median', 'middle'],
            'min': ['minimum', 'min', 'lowest', 'smallest'],
            'max': ['maximum', 'max', 'highest', 'largest'],
            'std': ['standard deviation', 'std', 'variation'],
            'variance': ['variance', 'var']
        }
        
        self.comparison_keywords = {
            'greater_than': ['greater than', 'more than', 'above', '>', 'higher than'],
            'less_than': ['less than', 'below', '<', 'lower than'],
            'equal_to': ['equal to', '=', 'equals', 'same as'],
            'not_equal': ['not equal', '!=', 'different from'],
            'between': ['between', 'from', 'to'],
            'in': ['in', 'among', 'within']
        }
        
        self.time_keywords = {
            'days': ['day', 'days'],
            'weeks': ['week', 'weeks'],
            'months': ['month', 'months'],
            'years': ['year', 'years'],
            'baseline': ['baseline', 'start', 'beginning'],
            'follow_up': ['follow up', 'follow-up', 'end', 'final']
        }
    
    def process_query(self, query: str, schema_info: Dict[str, Any], 
                     data_source: DataSource = DataSource.SQL) -> QueryResult:
        """Process natural language query and generate appropriate code."""
        # Clean and normalize query
        normalized_query = self._normalize_query(query)
        
        # Extract intent
        intent = self._extract_intent(normalized_query, schema_info)
        
        # Generate code based on intent and data source
        if data_source == DataSource.SQL:
            sql_query = self._generate_sql(intent, schema_info)
            python_code = None
        else:
            python_code = self._generate_python(intent, schema_info)
            sql_query = None
        
        # Generate explanation
        explanation = self._generate_explanation(intent, query)
        
        # Determine confidence
        confidence = self._calculate_confidence(intent, normalized_query)
        
        # Suggest visualization
        visualization = self._suggest_visualization(intent)
        
        # Determine data requirements
        data_requirements = self._determine_data_requirements(intent, schema_info)
        
        return QueryResult(
            sql_query=sql_query,
            python_code=python_code,
            explanation=explanation,
            confidence=confidence,
            suggested_visualization=visualization,
            data_requirements=data_requirements
        )
    
    def _normalize_query(self, query: str) -> str:
        """Normalize query for processing."""
        # Convert to lowercase
        normalized = query.lower()
        
        # Remove extra whitespace
        normalized = re.sub(r'\s+', ' ', normalized)
        
        # Handle common abbreviations
        abbreviations = {
            'ae': 'adverse event',
            'sae': 'serious adverse event',
            'pt': 'preferred term',
            'soc': 'system organ class',
            'ctcae': 'common terminology criteria for adverse events',
            'wbc': 'white blood cell',
            'rbc': 'red blood cell',
            'hgb': 'hemoglobin',
            'plt': 'platelet',
            'alt': 'alanine aminotransferase',
            'ast': 'aspartate aminotransferase',
            'bun': 'blood urea nitrogen',
            'creat': 'creatinine'
        }
        
        for abbr, full in abbreviations.items():
            normalized = re.sub(r'\b' + abbr + r'\b', full, normalized)
        
        return normalized.strip()
    
    def _extract_intent(self, query: str, schema_info: Dict[str, Any]) -> QueryIntent:
        """Extract structured intent from natural language query."""
        # Determine query type
        query_type = self._determine_query_type(query)
        
        # Determine data source (default to SQL for now)
        data_source = DataSource.SQL
        
        # Extract tables
        tables = self._extract_tables(query, schema_info)
        
        # Extract columns
        columns = self._extract_columns(query, schema_info, tables)
        
        # Extract filters
        filters = self._extract_filters(query, schema_info, tables)
        
        # Extract aggregations
        aggregations = self._extract_aggregations(query)
        
        # Extract groupings
        groupings = self._extract_groupings(query, schema_info, tables)
        
        # Extract orderings
        orderings = self._extract_orderings(query)
        
        # Extract time analysis
        time_analysis = self._extract_time_analysis(query)
        
        # Extract statistical analysis
        statistical_analysis = self._extract_statistical_analysis(query)
        
        # Determine visualization hint
        visualization_hint = self._extract_visualization_hint(query)
        
        return QueryIntent(
            query_type=query_type,
            data_source=data_source,
            tables=tables,
            columns=columns,
            filters=filters,
            aggregations=aggregations,
            groupings=groupings,
            orderings=orderings,
            time_analysis=time_analysis,
            statistical_analysis=statistical_analysis,
            visualization_hint=visualization_hint
        )
    
    def _determine_query_type(self, query: str) -> QueryType:
        """Determine the type of query based on keywords."""
        # Check for aggregation keywords
        for agg_type, keywords in self.aggregation_keywords.items():
            if any(keyword in query for keyword in keywords):
                return QueryType.AGGREGATE
        
        # Check for comparison keywords
        if any(keyword in query for keyword in ['compare', 'difference', 'versus', 'vs']):
            return QueryType.COMPARISON
        
        # Check for time-related keywords
        if any(keyword in query for keyword in self.time_keywords.values()):
            return QueryType.TIME_SERIES
        
        # Check for statistical keywords
        if any(keyword in query for keyword in ['correlation', 'significance', 'p-value', 'confidence']):
            return QueryType.STATISTICAL
        
        # Check for trend keywords
        if any(keyword in query for keyword in ['trend', 'change', 'increase', 'decrease']):
            return QueryType.TREND
        
        # Check for distribution keywords
        if any(keyword in query for keyword in ['distribution', 'histogram', 'frequency']):
            return QueryType.DISTRIBUTION
        
        # Default to select
        return QueryType.SELECT
    
    def _extract_tables(self, query: str, schema_info: Dict[str, Any]) -> List[str]:
        """Extract relevant tables from query."""
        tables = []
        available_tables = list(schema_info.keys())
        
        # Look for explicit table mentions
        for table in available_tables:
            if table.lower() in query:
                tables.append(table)
        
        # If no explicit tables mentioned, infer from context
        if not tables:
            # Check for clinical trial context
            if any(pattern in query for patterns in self.clinical_patterns.values() 
                   for pattern in patterns):
                # Default to common clinical trial tables
                if 'patients' in available_tables:
                    tables.append('patients')
                if 'adverse_events' in available_tables:
                    tables.append('adverse_events')
                if 'laboratory' in available_tables:
                    tables.append('laboratory')
            else:
                # Use first available table as default
                if available_tables:
                    tables.append(available_tables[0])
        
        return tables
    
    def _extract_columns(self, query: str, schema_info: Dict[str, Any], tables: List[str]) -> List[str]:
        """Extract relevant columns from query."""
        columns = []
        
        for table in tables:
            if table in schema_info:
                table_columns = list(schema_info[table]['columns'].keys())
                
                # Look for explicit column mentions
                for col in table_columns:
                    if col.lower() in query:
                        columns.append(f"{table}.{col}")
                
                # If no explicit columns, infer from context
                if not any(col.lower() in query for col in table_columns):
                    # Add common columns based on query type
                    if 'age' in query and 'age' in table_columns:
                        columns.append(f"{table}.age")
                    if 'sex' in query and 'sex' in table_columns:
                        columns.append(f"{table}.sex")
                    if 'treatment' in query and 'treatment' in table_columns:
                        columns.append(f"{table}.treatment")
        
        return columns
    
    def _extract_filters(self, query: str, schema_info: Dict[str, Any], tables: List[str]) -> List[Dict[str, Any]]:
        """Extract filter conditions from query."""
        filters = []
        
        # Look for comparison patterns
        for comp_type, keywords in self.comparison_keywords.items():
            for keyword in keywords:
                if keyword in query:
                    # Extract the condition (simplified)
                    pattern = rf'{keyword}\s+([^\s]+)'
                    match = re.search(pattern, query)
                    if match:
                        value = match.group(1)
                        filters.append({
                            'type': comp_type,
                            'value': value,
                            'keyword': keyword
                        })
        
        # Look for specific clinical conditions
        if 'over 65' in query or 'older than 65' in query:
            filters.append({
                'type': 'greater_than',
                'value': '65',
                'column': 'age'
            })
        
        if 'male' in query:
            filters.append({
                'type': 'equal_to',
                'value': 'M',
                'column': 'sex'
            })
        
        if 'female' in query:
            filters.append({
                'type': 'equal_to',
                'value': 'F',
                'column': 'sex'
            })
        
        return filters
    
    def _extract_aggregations(self, query: str) -> List[Dict[str, Any]]:
        """Extract aggregation functions from query."""
        aggregations = []
        
        for agg_type, keywords in self.aggregation_keywords.items():
            for keyword in keywords:
                if keyword in query:
                    aggregations.append({
                        'function': agg_type,
                        'keyword': keyword
                    })
        
        return aggregations
    
    def _extract_groupings(self, query: str, schema_info: Dict[str, Any], tables: List[str]) -> List[str]:
        """Extract grouping columns from query."""
        groupings = []
        
        # Look for "by" patterns
        by_pattern = r'by\s+([^\s]+)'
        matches = re.findall(by_pattern, query)
        
        for match in matches:
            # Check if the match corresponds to a column in the tables
            for table in tables:
                if table in schema_info:
                    table_columns = list(schema_info[table]['columns'].keys())
                    if match.lower() in [col.lower() for col in table_columns]:
                        groupings.append(f"{table}.{match}")
        
        return groupings
    
    def _extract_orderings(self, query: str) -> List[Dict[str, str]]:
        """Extract ordering specifications from query."""
        orderings = []
        
        # Look for ordering keywords
        if 'ascending' in query or 'asc' in query:
            orderings.append({'direction': 'ASC'})
        elif 'descending' in query or 'desc' in query:
            orderings.append({'direction': 'DESC'})
        elif 'highest' in query or 'top' in query:
            orderings.append({'direction': 'DESC'})
        elif 'lowest' in query or 'bottom' in query:
            orderings.append({'direction': 'ASC'})
        
        return orderings
    
    def _extract_time_analysis(self, query: str) -> Optional[Dict[str, Any]]:
        """Extract time analysis requirements from query."""
        time_analysis = {}
        
        # Check for time keywords
        for time_type, keywords in self.time_keywords.items():
            for keyword in keywords:
                if keyword in query:
                    time_analysis['type'] = time_type
                    time_analysis['keyword'] = keyword
                    break
        
        # Look for time ranges
        if 'baseline' in query:
            time_analysis['baseline'] = True
        if 'follow up' in query or 'follow-up' in query:
            time_analysis['follow_up'] = True
        
        return time_analysis if time_analysis else None
    
    def _extract_statistical_analysis(self, query: str) -> Optional[Dict[str, Any]]:
        """Extract statistical analysis requirements from query."""
        statistical_analysis = {}
        
        if 'correlation' in query:
            statistical_analysis['correlation'] = True
        if 'significance' in query or 'p-value' in query:
            statistical_analysis['significance'] = True
        if 'confidence interval' in query:
            statistical_analysis['confidence_interval'] = True
        
        return statistical_analysis if statistical_analysis else None
    
    def _extract_visualization_hint(self, query: str) -> Optional[str]:
        """Extract visualization hints from query."""
        if 'chart' in query or 'graph' in query or 'plot' in query:
            if 'bar' in query:
                return 'bar_chart'
            elif 'line' in query:
                return 'line_chart'
            elif 'scatter' in query:
                return 'scatter_plot'
            elif 'histogram' in query:
                return 'histogram'
            else:
                return 'chart'
        
        return None
    
    def _generate_sql(self, intent: QueryIntent, schema_info: Dict[str, Any]) -> str:
        """Generate SQL query from intent."""
        sql_parts = []
        
        # SELECT clause
        if intent.columns:
            select_clause = f"SELECT {', '.join(intent.columns)}"
        else:
            select_clause = "SELECT *"
        
        # Add aggregations
        if intent.aggregations:
            agg_functions = []
            for agg in intent.aggregations:
                if agg['function'] == 'count':
                    agg_functions.append("COUNT(*)")
                elif agg['function'] == 'average':
                    agg_functions.append("AVG(column_name)")  # Placeholder
                # Add more aggregation functions as needed
            
            if agg_functions:
                select_clause = f"SELECT {', '.join(agg_functions)}"
        
        sql_parts.append(select_clause)
        
        # FROM clause
        if intent.tables:
            from_clause = f"FROM {intent.tables[0]}"
            sql_parts.append(from_clause)
        
        # WHERE clause
        if intent.filters:
            where_conditions = []
            for filter_cond in intent.filters:
                if filter_cond['type'] == 'greater_than':
                    where_conditions.append(f"age > {filter_cond['value']}")
                elif filter_cond['type'] == 'equal_to':
                    if 'column' in filter_cond:
                        where_conditions.append(f"{filter_cond['column']} = '{filter_cond['value']}'")
            
            if where_conditions:
                sql_parts.append(f"WHERE {' AND '.join(where_conditions)}")
        
        # GROUP BY clause
        if intent.groupings:
            sql_parts.append(f"GROUP BY {', '.join(intent.groupings)}")
        
        # ORDER BY clause
        if intent.orderings:
            order_direction = intent.orderings[0]['direction']
            sql_parts.append(f"ORDER BY column_name {order_direction}")
        
        # LIMIT clause (default to 100 for safety)
        sql_parts.append("LIMIT 100")
        
        return " ".join(sql_parts)
    
    def _generate_python(self, intent: QueryIntent, schema_info: Dict[str, Any]) -> str:
        """Generate Python/pandas code from intent."""
        python_lines = []
        
        # Import statements
        python_lines.append("import pandas as pd")
        python_lines.append("import numpy as np")
        python_lines.append("")
        
        # Load data (assuming data is already loaded)
        if intent.tables:
            table_name = intent.tables[0]
            python_lines.append(f"# Working with {table_name} data")
            python_lines.append(f"df = {table_name}")
            python_lines.append("")
        
        # Apply filters
        if intent.filters:
            python_lines.append("# Apply filters")
            for filter_cond in intent.filters:
                if filter_cond['type'] == 'greater_than' and 'column' in filter_cond:
                    python_lines.append(f"df = df[df['{filter_cond['column']}'] > {filter_cond['value']}]")
                elif filter_cond['type'] == 'equal_to' and 'column' in filter_cond:
                    python_lines.append(f"df = df[df['{filter_cond['column']}'] == '{filter_cond['value']}']")
            python_lines.append("")
        
        # Apply aggregations
        if intent.aggregations:
            python_lines.append("# Calculate aggregations")
            for agg in intent.aggregations:
                if agg['function'] == 'count':
                    python_lines.append("result = len(df)")
                elif agg['function'] == 'average':
                    python_lines.append("result = df['column_name'].mean()")
                # Add more aggregation functions as needed
        else:
            # Default analysis
            python_lines.append("# Display results")
            python_lines.append("result = df.head(10)")
        
        python_lines.append("")
        python_lines.append("print(result)")
        
        return "\n".join(python_lines)
    
    def _generate_explanation(self, intent: QueryIntent, original_query: str) -> str:
        """Generate human-readable explanation of the query processing."""
        explanation_parts = []
        
        explanation_parts.append(f"Processing query: '{original_query}'")
        explanation_parts.append(f"Query type: {intent.query_type.value}")
        
        if intent.tables:
            explanation_parts.append(f"Tables involved: {', '.join(intent.tables)}")
        
        if intent.columns:
            explanation_parts.append(f"Columns selected: {', '.join(intent.columns)}")
        
        if intent.filters:
            explanation_parts.append(f"Filters applied: {len(intent.filters)} conditions")
        
        if intent.aggregations:
            agg_functions = [agg['function'] for agg in intent.aggregations]
            explanation_parts.append(f"Aggregations: {', '.join(agg_functions)}")
        
        if intent.groupings:
            explanation_parts.append(f"Grouping by: {', '.join(intent.groupings)}")
        
        if intent.time_analysis:
            explanation_parts.append(f"Time analysis: {intent.time_analysis['type']}")
        
        if intent.statistical_analysis:
            stats = list(intent.statistical_analysis.keys())
            explanation_parts.append(f"Statistical analysis: {', '.join(stats)}")
        
        return "\n".join(explanation_parts)
    
    def _calculate_confidence(self, intent: QueryIntent, query: str) -> float:
        """Calculate confidence score for the query processing."""
        confidence = 0.5  # Base confidence
        
        # Increase confidence based on explicit elements
        if intent.tables:
            confidence += 0.2
        if intent.columns:
            confidence += 0.1
        if intent.filters:
            confidence += 0.1
        if intent.aggregations:
            confidence += 0.1
        
        # Decrease confidence for ambiguous queries
        if len(intent.tables) > 3:  # Too many tables might indicate confusion
            confidence -= 0.1
        
        if not intent.columns and not intent.aggregations:  # No clear selection
            confidence -= 0.2
        
        return max(0.0, min(1.0, confidence))
    
    def _suggest_visualization(self, intent: QueryIntent) -> Optional[str]:
        """Suggest appropriate visualization based on intent."""
        if intent.visualization_hint:
            return intent.visualization_hint
        
        if intent.query_type == QueryType.AGGREGATE:
            if intent.groupings:
                return 'bar_chart'
            else:
                return 'metric'
        
        elif intent.query_type == QueryType.TIME_SERIES:
            return 'line_chart'
        
        elif intent.query_type == QueryType.COMPARISON:
            return 'bar_chart'
        
        elif intent.query_type == QueryType.CORRELATION:
            return 'scatter_plot'
        
        elif intent.query_type == QueryType.DISTRIBUTION:
            return 'histogram'
        
        else:
            return 'table'
    
    def _determine_data_requirements(self, intent: QueryIntent, schema_info: Dict[str, Any]) -> List[str]:
        """Determine what data is required to answer the query."""
        requirements = []
        
        # Table requirements
        for table in intent.tables:
            if table in schema_info:
                requirements.append(f"Table: {table}")
        
        # Column requirements
        for column in intent.columns:
            requirements.append(f"Column: {column}")
        
        # Data quality requirements
        if intent.filters:
            requirements.append("Data quality: Filtered data")
        
        if intent.aggregations:
            requirements.append("Data quality: Aggregated data")
        
        # Time requirements
        if intent.time_analysis:
            requirements.append("Time series data required")
        
        # Statistical requirements
        if intent.statistical_analysis:
            requirements.append("Statistical analysis capabilities required")
        
        return requirements

# Example usage and testing
if __name__ == "__main__":
    # Create sample schema info
    sample_schema = {
        'patients': {
            'columns': {
                'subject_id': {'dtype': 'string'},
                'age': {'dtype': 'integer'},
                'sex': {'dtype': 'string'},
                'treatment': {'dtype': 'string'},
                'baseline_date': {'dtype': 'datetime'}
            }
        },
        'adverse_events': {
            'columns': {
                'subject_id': {'dtype': 'string'},
                'ae_term': {'dtype': 'string'},
                'ae_grade': {'dtype': 'integer'},
                'ae_date': {'dtype': 'datetime'}
            }
        }
    }
    
    # Initialize processor
    processor = NaturalLanguageQueryProcessor()
    
    # Test queries
    test_queries = [
        "Show me patients over 65",
        "What are the most common adverse events?",
        "Average age by treatment group",
        "Compare adverse event rates between treatments",
        "Show me the trend in laboratory values over time"
    ]
    
    for query in test_queries:
        print(f"\n=== Query: {query} ===")
        result = processor.process_query(query, sample_schema, DataSource.SQL)
        
        print(f"SQL Query: {result.sql_query}")
        print(f"Explanation: {result.explanation}")
        print(f"Confidence: {result.confidence:.2f}")
        print(f"Visualization: {result.suggested_visualization}")
        print(f"Requirements: {result.data_requirements}")
