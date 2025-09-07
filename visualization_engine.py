"""
Enhanced Visualization Engine for SmartSQL

This module provides comprehensive data visualization capabilities with
specialized support for clinical trial data analysis and interactive charts.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass
from enum import Enum
import json
from datetime import datetime, timedelta

class ChartType(Enum):
    """Supported chart types."""
    BAR = "bar"
    LINE = "line"
    SCATTER = "scatter"
    HISTOGRAM = "histogram"
    BOX = "box"
    VIOLIN = "violin"
    HEATMAP = "heatmap"
    PIE = "pie"
    DONUT = "donut"
    AREA = "area"
    TREEMAP = "treemap"
    SUNBURST = "sunburst"
    PARALLEL_CATEGORIES = "parallel_categories"
    PARALLEL_COORDINATES = "parallel_coordinates"
    SANKEY = "sankey"
    WATERFALL = "waterfall"
    FUNNEL = "funnel"
    GAUGE = "gauge"
    INDICATOR = "indicator"

class ClinicalChartType(Enum):
    """Clinical trial specific chart types."""
    KAPLAN_MEIER = "kaplan_meier"
    FOREST_PLOT = "forest_plot"
    WATERFALL_PLOT = "waterfall_plot"
    SPIDER_PLOT = "spider_plot"
    SWIM_LANE = "swim_lane"
    ADVERSE_EVENT_MATRIX = "adverse_event_matrix"
    LABORATORY_SHIFT = "laboratory_shift"
    VITAL_SIGNS_TREND = "vital_signs_trend"
    PATIENT_FLOW = "patient_flow"
    EFFICACY_RESPONSE = "efficacy_response"

@dataclass
class VisualizationConfig:
    """Configuration for visualization generation."""
    chart_type: ChartType
    title: str
    x_axis: Optional[str] = None
    y_axis: Optional[str] = None
    color_column: Optional[str] = None
    size_column: Optional[str] = None
    facet_column: Optional[str] = None
    animation_column: Optional[str] = None
    width: int = 800
    height: int = 600
    theme: str = "plotly_white"
    color_palette: Optional[List[str]] = None
    show_legend: bool = True
    show_grid: bool = True
    interactive: bool = True

@dataclass
class ClinicalVisualizationConfig(VisualizationConfig):
    """Clinical trial specific visualization configuration."""
    clinical_chart_type: ClinicalChartType
    treatment_groups: Optional[List[str]] = None
    time_points: Optional[List[str]] = None
    endpoints: Optional[List[str]] = None
    safety_thresholds: Optional[Dict[str, float]] = None
    efficacy_thresholds: Optional[Dict[str, float]] = None
    confidence_intervals: bool = True
    p_values: bool = True
    regulatory_compliant: bool = True

class VisualizationEngine:
    """Enhanced visualization engine with clinical trial specialization."""
    
    def __init__(self):
        self.clinical_color_palettes = {
            'treatment_groups': ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'],
            'safety': ['#e74c3c', '#f39c12', '#f1c40f', '#2ecc71', '#3498db'],
            'efficacy': ['#9b59b6', '#e67e22', '#1abc9c', '#34495e', '#e74c3c'],
            'demographics': ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6']
        }
        
        self.chart_recommendations = {
            'categorical_vs_numeric': ChartType.BAR,
            'time_series': ChartType.LINE,
            'correlation': ChartType.SCATTER,
            'distribution': ChartType.HISTOGRAM,
            'comparison': ChartType.BOX,
            'proportions': ChartType.PIE,
            'hierarchical': ChartType.TREEMAP,
            'flow': ChartType.SANKEY
        }
    
    def create_visualization(self, data: pd.DataFrame, config: VisualizationConfig) -> go.Figure:
        """Create visualization based on configuration."""
        if config.chart_type == ChartType.BAR:
            return self._create_bar_chart(data, config)
        elif config.chart_type == ChartType.LINE:
            return self._create_line_chart(data, config)
        elif config.chart_type == ChartType.SCATTER:
            return self._create_scatter_plot(data, config)
        elif config.chart_type == ChartType.HISTOGRAM:
            return self._create_histogram(data, config)
        elif config.chart_type == ChartType.BOX:
            return self._create_box_plot(data, config)
        elif config.chart_type == ChartType.HEATMAP:
            return self._create_heatmap(data, config)
        elif config.chart_type == ChartType.PIE:
            return self._create_pie_chart(data, config)
        else:
            return self._create_default_chart(data, config)
    
    def create_clinical_visualization(self, data: pd.DataFrame, 
                                    config: ClinicalVisualizationConfig) -> go.Figure:
        """Create clinical trial specific visualization."""
        if config.clinical_chart_type == ClinicalChartType.KAPLAN_MEIER:
            return self._create_kaplan_meier_plot(data, config)
        elif config.clinical_chart_type == ClinicalChartType.FOREST_PLOT:
            return self._create_forest_plot(data, config)
        elif config.clinical_chart_type == ClinicalChartType.WATERFALL_PLOT:
            return self._create_waterfall_plot(data, config)
        elif config.clinical_chart_type == ClinicalChartType.ADVERSE_EVENT_MATRIX:
            return self._create_adverse_event_matrix(data, config)
        elif config.clinical_chart_type == ClinicalChartType.LABORATORY_SHIFT:
            return self._create_laboratory_shift_plot(data, config)
        elif config.clinical_chart_type == ClinicalChartType.PATIENT_FLOW:
            return self._create_patient_flow_diagram(data, config)
        else:
            return self._create_default_clinical_chart(data, config)
    
    def auto_recommend_visualization(self, data: pd.DataFrame, 
                                   query_context: Optional[str] = None) -> VisualizationConfig:
        """Automatically recommend visualization based on data characteristics."""
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        categorical_cols = data.select_dtypes(include=['object', 'category']).columns
        datetime_cols = data.select_dtypes(include=['datetime64']).columns
        
        # Determine chart type based on data characteristics
        if len(numeric_cols) >= 2 and len(categorical_cols) >= 1:
            chart_type = ChartType.BAR
            x_axis = categorical_cols[0]
            y_axis = numeric_cols[0]
        elif len(datetime_cols) >= 1 and len(numeric_cols) >= 1:
            chart_type = ChartType.LINE
            x_axis = datetime_cols[0]
            y_axis = numeric_cols[0]
        elif len(numeric_cols) >= 2:
            chart_type = ChartType.SCATTER
            x_axis = numeric_cols[0]
            y_axis = numeric_cols[1]
        elif len(numeric_cols) >= 1:
            chart_type = ChartType.HISTOGRAM
            x_axis = numeric_cols[0]
        else:
            chart_type = ChartType.BAR
            x_axis = categorical_cols[0] if categorical_cols else None
        
        # Generate title based on context
        title = self._generate_title(data, query_context, chart_type)
        
        return VisualizationConfig(
            chart_type=chart_type,
            title=title,
            x_axis=x_axis,
            y_axis=y_axis,
            color_column=categorical_cols[0] if categorical_cols else None
        )
    
    def _create_bar_chart(self, data: pd.DataFrame, config: VisualizationConfig) -> go.Figure:
        """Create bar chart."""
        if config.x_axis and config.y_axis:
            fig = px.bar(
                data, 
                x=config.x_axis, 
                y=config.y_axis,
                color=config.color_column,
                title=config.title,
                width=config.width,
                height=config.height
            )
        else:
            # Count plot
            if config.x_axis:
                value_counts = data[config.x_axis].value_counts()
                fig = px.bar(
                    x=value_counts.index,
                    y=value_counts.values,
                    title=config.title,
                    width=config.width,
                    height=config.height
                )
            else:
                # Default to first categorical column
                cat_col = data.select_dtypes(include=['object', 'category']).columns[0]
                value_counts = data[cat_col].value_counts()
                fig = px.bar(
                    x=value_counts.index,
                    y=value_counts.values,
                    title=config.title,
                    width=config.width,
                    height=config.height
                )
        
        self._apply_common_styling(fig, config)
        return fig
    
    def _create_line_chart(self, data: pd.DataFrame, config: VisualizationConfig) -> go.Figure:
        """Create line chart."""
        if config.x_axis and config.y_axis:
            fig = px.line(
                data,
                x=config.x_axis,
                y=config.y_axis,
                color=config.color_column,
                title=config.title,
                width=config.width,
                height=config.height
            )
        else:
            # Time series of first numeric column
            numeric_cols = data.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                fig = px.line(
                    data,
                    y=numeric_cols[0],
                    title=config.title,
                    width=config.width,
                    height=config.height
                )
            else:
                fig = self._create_default_chart(data, config)
        
        self._apply_common_styling(fig, config)
        return fig
    
    def _create_scatter_plot(self, data: pd.DataFrame, config: VisualizationConfig) -> go.Figure:
        """Create scatter plot."""
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) >= 2:
            x_col = config.x_axis or numeric_cols[0]
            y_col = config.y_axis or numeric_cols[1]
            
            fig = px.scatter(
                data,
                x=x_col,
                y=y_col,
                color=config.color_column,
                size=config.size_column,
                title=config.title,
                width=config.width,
                height=config.height
            )
            
            # Add trend line
            fig.add_trace(go.Scatter(
                x=data[x_col],
                y=np.poly1d(np.polyfit(data[x_col].dropna(), data[y_col].dropna(), 1))(data[x_col].dropna()),
                mode='lines',
                name='Trend Line',
                line=dict(dash='dash', color='red')
            ))
        else:
            fig = self._create_default_chart(data, config)
        
        self._apply_common_styling(fig, config)
        return fig
    
    def _create_histogram(self, data: pd.DataFrame, config: VisualizationConfig) -> go.Figure:
        """Create histogram."""
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) > 0:
            col = config.x_axis or numeric_cols[0]
            fig = px.histogram(
                data,
                x=col,
                color=config.color_column,
                title=config.title,
                width=config.width,
                height=config.height
            )
        else:
            fig = self._create_default_chart(data, config)
        
        self._apply_common_styling(fig, config)
        return fig
    
    def _create_box_plot(self, data: pd.DataFrame, config: VisualizationConfig) -> go.Figure:
        """Create box plot."""
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        categorical_cols = data.select_dtypes(include=['object', 'category']).columns
        
        if len(numeric_cols) > 0 and len(categorical_cols) > 0:
            y_col = config.y_axis or numeric_cols[0]
            x_col = config.x_axis or categorical_cols[0]
            
            fig = px.box(
                data,
                x=x_col,
                y=y_col,
                color=config.color_column,
                title=config.title,
                width=config.width,
                height=config.height
            )
        else:
            fig = self._create_default_chart(data, config)
        
        self._apply_common_styling(fig, config)
        return fig
    
    def _create_heatmap(self, data: pd.DataFrame, config: VisualizationConfig) -> go.Figure:
        """Create heatmap."""
        numeric_data = data.select_dtypes(include=[np.number])
        
        if len(numeric_data.columns) > 1:
            corr_matrix = numeric_data.corr()
            fig = px.imshow(
                corr_matrix,
                title=config.title,
                width=config.width,
                height=config.height,
                color_continuous_scale='RdBu'
            )
        else:
            fig = self._create_default_chart(data, config)
        
        self._apply_common_styling(fig, config)
        return fig
    
    def _create_pie_chart(self, data: pd.DataFrame, config: VisualizationConfig) -> go.Figure:
        """Create pie chart."""
        categorical_cols = data.select_dtypes(include=['object', 'category']).columns
        
        if len(categorical_cols) > 0:
            col = config.x_axis or categorical_cols[0]
            value_counts = data[col].value_counts()
            
            fig = px.pie(
                values=value_counts.values,
                names=value_counts.index,
                title=config.title,
                width=config.width,
                height=config.height
            )
        else:
            fig = self._create_default_chart(data, config)
        
        self._apply_common_styling(fig, config)
        return fig
    
    def _create_kaplan_meier_plot(self, data: pd.DataFrame, 
                                 config: ClinicalVisualizationConfig) -> go.Figure:
        """Create Kaplan-Meier survival plot."""
        # This is a simplified version - in practice, you'd use lifelines or similar
        fig = go.Figure()
        
        if config.treatment_groups:
            for i, group in enumerate(config.treatment_groups):
                group_data = data[data.get('treatment_group', '') == group]
                
                # Simplified survival curve (replace with actual KM calculation)
                time_points = np.linspace(0, 100, 50)
                survival_prob = np.exp(-time_points * (0.01 + i * 0.005))
                
                fig.add_trace(go.Scatter(
                    x=time_points,
                    y=survival_prob,
                    mode='lines',
                    name=f'Treatment {group}',
                    line=dict(color=self.clinical_color_palettes['treatment_groups'][i % len(self.clinical_color_palettes['treatment_groups'])])
                ))
        
        fig.update_layout(
            title=config.title,
            xaxis_title='Time (days)',
            yaxis_title='Survival Probability',
            width=config.width,
            height=config.height
        )
        
        return fig
    
    def _create_forest_plot(self, data: pd.DataFrame, 
                           config: ClinicalVisualizationConfig) -> go.Figure:
        """Create forest plot for meta-analysis."""
        fig = go.Figure()
        
        # Simplified forest plot
        studies = ['Study 1', 'Study 2', 'Study 3', 'Study 4', 'Study 5']
        effect_sizes = [0.5, 0.8, 0.3, 0.9, 0.6]
        confidence_intervals = [(0.2, 0.8), (0.4, 1.2), (0.1, 0.5), (0.5, 1.3), (0.3, 0.9)]
        
        for i, (study, effect, ci) in enumerate(zip(studies, effect_sizes, confidence_intervals)):
            fig.add_trace(go.Scatter(
                x=[effect],
                y=[study],
                mode='markers',
                marker=dict(size=10, color=self.clinical_color_palettes['efficacy'][i % len(self.clinical_color_palettes['efficacy'])]),
                error_x=dict(
                    type='data',
                    symmetric=False,
                    array=[ci[1] - effect],
                    arrayminus=[effect - ci[0]]
                ),
                name=study
            ))
        
        # Add vertical line at no effect
        fig.add_vline(x=0, line_dash="dash", line_color="red", annotation_text="No Effect")
        
        fig.update_layout(
            title=config.title,
            xaxis_title='Effect Size (95% CI)',
            yaxis_title='Study',
            width=config.width,
            height=config.height
        )
        
        return fig
    
    def _create_waterfall_plot(self, data: pd.DataFrame, 
                              config: ClinicalVisualizationConfig) -> go.Figure:
        """Create waterfall plot for efficacy analysis."""
        # Simplified waterfall plot
        categories = ['Baseline', 'Week 4', 'Week 8', 'Week 12', 'Week 16', 'Final']
        values = [0, 10, 15, 20, 18, 25]
        
        fig = go.Figure(go.Waterfall(
            name="Efficacy Response",
            orientation="v",
            measure=["absolute", "relative", "relative", "relative", "relative", "total"],
            x=categories,
            y=values,
            connector={"line": {"color": "rgb(63, 63, 63)"}},
        ))
        
        fig.update_layout(
            title=config.title,
            showlegend=False,
            width=config.width,
            height=config.height
        )
        
        return fig
    
    def _create_adverse_event_matrix(self, data: pd.DataFrame, 
                                   config: ClinicalVisualizationConfig) -> go.Figure:
        """Create adverse event matrix heatmap."""
        # Create sample adverse event data
        ae_terms = ['Headache', 'Nausea', 'Fatigue', 'Dizziness', 'Rash']
        treatment_groups = ['Placebo', 'Treatment A', 'Treatment B']
        
        # Generate sample incidence rates
        incidence_matrix = np.random.uniform(0.05, 0.3, (len(ae_terms), len(treatment_groups)))
        
        fig = px.imshow(
            incidence_matrix,
            x=treatment_groups,
            y=ae_terms,
            color_continuous_scale='Reds',
            title=config.title,
            width=config.width,
            height=config.height
        )
        
        fig.update_layout(
            xaxis_title='Treatment Group',
            yaxis_title='Adverse Event'
        )
        
        return fig
    
    def _create_laboratory_shift_plot(self, data: pd.DataFrame, 
                                    config: ClinicalVisualizationConfig) -> go.Figure:
        """Create laboratory shift table visualization."""
        # Create sample lab shift data
        lab_parameters = ['ALT', 'AST', 'Bilirubin', 'Creatinine', 'WBC']
        shift_categories = ['Normal to High', 'Normal to Normal', 'High to Normal', 'High to High']
        
        fig = make_subplots(
            rows=1, cols=len(lab_parameters),
            subplot_titles=lab_parameters,
            specs=[[{"type": "pie"}] * len(lab_parameters)]
        )
        
        for i, param in enumerate(lab_parameters):
            # Generate sample shift data
            shift_data = np.random.dirichlet([1, 4, 1, 2])  # Normalize to 1
            
            fig.add_trace(
                go.Pie(
                    labels=shift_categories,
                    values=shift_data,
                    name=param,
                    showlegend=False
                ),
                row=1, col=i+1
            )
        
        fig.update_layout(
            title=config.title,
            width=config.width,
            height=config.height
        )
        
        return fig
    
    def _create_patient_flow_diagram(self, data: pd.DataFrame, 
                                   config: ClinicalVisualizationConfig) -> go.Figure:
        """Create patient flow diagram."""
        # Sample patient flow data
        stages = ['Screened', 'Randomized', 'Treated', 'Completed', 'Discontinued']
        counts = [100, 80, 75, 60, 15]
        
        fig = go.Figure(go.Sankey(
            node=dict(
                pad=15,
                thickness=20,
                line=dict(color="black", width=0.5),
                label=stages,
                color="blue"
            ),
            link=dict(
                source=[0, 1, 2, 3],
                target=[1, 2, 3, 4],
                value=[80, 75, 60, 15]
            )
        ))
        
        fig.update_layout(
            title=config.title,
            width=config.width,
            height=config.height
        )
        
        return fig
    
    def _create_default_chart(self, data: pd.DataFrame, config: VisualizationConfig) -> go.Figure:
        """Create default chart when specific type is not available."""
        fig = go.Figure()
        
        # Simple bar chart of first column
        if len(data.columns) > 0:
            first_col = data.columns[0]
            if data[first_col].dtype in ['object', 'category']:
                value_counts = data[first_col].value_counts()
                fig.add_trace(go.Bar(
                    x=value_counts.index,
                    y=value_counts.values,
                    name=first_col
                ))
            else:
                fig.add_trace(go.Histogram(
                    x=data[first_col],
                    name=first_col
                ))
        
        fig.update_layout(
            title=config.title,
            width=config.width,
            height=config.height
        )
        
        return fig
    
    def _create_default_clinical_chart(self, data: pd.DataFrame, 
                                     config: ClinicalVisualizationConfig) -> go.Figure:
        """Create default clinical chart."""
        return self._create_default_chart(data, config)
    
    def _apply_common_styling(self, fig: go.Figure, config: VisualizationConfig):
        """Apply common styling to charts."""
        fig.update_layout(
            template=config.theme,
            showlegend=config.show_legend,
            width=config.width,
            height=config.height,
            font=dict(size=12),
            margin=dict(l=50, r=50, t=50, b=50)
        )
        
        if config.show_grid:
            fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')
            fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')
    
    def _generate_title(self, data: pd.DataFrame, query_context: Optional[str], 
                       chart_type: ChartType) -> str:
        """Generate appropriate title for the chart."""
        if query_context:
            return f"Analysis: {query_context}"
        
        # Generate title based on data characteristics
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        categorical_cols = data.select_dtypes(include=['object', 'category']).columns
        
        if chart_type == ChartType.BAR:
            if len(categorical_cols) > 0 and len(numeric_cols) > 0:
                return f"{numeric_cols[0]} by {categorical_cols[0]}"
            elif len(categorical_cols) > 0:
                return f"Distribution of {categorical_cols[0]}"
        elif chart_type == ChartType.LINE:
            if len(numeric_cols) > 0:
                return f"Trend of {numeric_cols[0]}"
        elif chart_type == ChartType.SCATTER:
            if len(numeric_cols) >= 2:
                return f"{numeric_cols[0]} vs {numeric_cols[1]}"
        elif chart_type == ChartType.HISTOGRAM:
            if len(numeric_cols) > 0:
                return f"Distribution of {numeric_cols[0]}"
        
        return "Data Analysis"
    
    def create_dashboard(self, visualizations: List[Tuple[str, go.Figure]], 
                        title: str = "Data Analysis Dashboard") -> go.Figure:
        """Create a dashboard with multiple visualizations."""
        # Calculate grid layout
        n_viz = len(visualizations)
        cols = min(3, n_viz)
        rows = (n_viz + cols - 1) // cols
        
        fig = make_subplots(
            rows=rows,
            cols=cols,
            subplot_titles=[title for title, _ in visualizations],
            specs=[[{"type": "scatter"}] * cols] * rows
        )
        
        for i, (viz_title, viz_fig) in enumerate(visualizations):
            row = i // cols + 1
            col = i % cols + 1
            
            # Add traces from the visualization
            for trace in viz_fig.data:
                fig.add_trace(trace, row=row, col=col)
        
        fig.update_layout(
            title=title,
            height=rows * 400,
            showlegend=False
        )
        
        return fig

# Example usage and testing
if __name__ == "__main__":
    # Create sample data
    np.random.seed(42)
    sample_data = pd.DataFrame({
        'treatment_group': np.random.choice(['Placebo', 'Treatment A', 'Treatment B'], 100),
        'age': np.random.normal(50, 15, 100),
        'response_rate': np.random.uniform(0.1, 0.9, 100),
        'adverse_events': np.random.poisson(2, 100),
        'visit_date': pd.date_range('2023-01-01', periods=100, freq='D')
    })
    
    # Initialize visualization engine
    engine = VisualizationEngine()
    
    # Test auto-recommendation
    config = engine.auto_recommend_visualization(sample_data, "Treatment response analysis")
    print(f"Recommended chart type: {config.chart_type.value}")
    print(f"Title: {config.title}")
    print(f"X-axis: {config.x_axis}")
    print(f"Y-axis: {config.y_axis}")
    
    # Create visualization
    fig = engine.create_visualization(sample_data, config)
    print(f"Created {config.chart_type.value} chart")
    
    # Test clinical visualization
    clinical_config = ClinicalVisualizationConfig(
        chart_type=ChartType.LINE,
        clinical_chart_type=ClinicalChartType.KAPLAN_MEIER,
        title="Kaplan-Meier Survival Analysis",
        treatment_groups=['Placebo', 'Treatment A', 'Treatment B'],
        width=800,
        height=600
    )
    
    clinical_fig = engine.create_clinical_visualization(sample_data, clinical_config)
    print("Created Kaplan-Meier plot")
