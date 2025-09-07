# AI-Powered SQL Query Automation System
This document details the requirements for developers to implement the generative AI-powered SQL query automation system.

---

## 1. Functional Requirements

### 1.1 Natural Language Query Processing
- **Input**: Plain English question entered in the React frontend.
- **Process**:
  - Frontend sends request to FastAPI endpoint `/nlp-to-sql`.
  - Backend passes input to LangChain + fine-tuned LLM.
  - AI generates a syntactically correct SQL query.
- **Output**: Validated SQL string executed against PostgreSQL DB.

### 1.2 Data Ingestion
- **Supported formats**: CSV, SAS7BDAT.
- **Process**:
  - Upload via frontend file component → send to FastAPI `/upload` endpoint.
  - Backend parses file with Pandas & Pyreadstat.
  - Store metadata (columns, datatypes, inferred schema).

### 1.3 Automated Schema Inference
- Detect table headers, column types, and relationships.
- Handle missing headers or irregular formatting.
- Expose schema to frontend for user confirmation/editing.

### 1.4 Query Execution & Visualization
- Execute generated SQL using SQLAlchemy.
- Return results to frontend in JSON.
- Frontend displays:
  - Tabular results.
  - Optionally: chart visualization for numeric/time-series queries.

### 1.5 Error Handling & Feedback
- Types of errors:
  - Schema mismatch.
  - Invalid SQL.
  - Missing metadata.
- Provide actionable error messages (e.g., “Column X not found, did you mean Y?”).

### 1.6 Authentication & Access Control
- OAuth 2.0 authentication flow with JWT tokens.
- Optional Role-Based Access Control (RBAC):
  - Admin, Researcher, Viewer roles.
- Audit logging of queries and results.

---

## 2. Non-Functional Requirements

- **Usability**: UI should be simple enough for non-technical clinical researchers.
- **Performance**:
  - Query processing should return results within ~3s for datasets ≤ 1M rows.
- **Scalability**:
  - Modular microservice-style architecture.
  - Independent scaling of AI engine, backend API, and frontend.
- **Maintainability**:
  - Use code linting (flake8 for Python, ESLint for JS).
  - Provide API documentation (FastAPI auto-docs + OpenAPI).
  - Unit and integration tests for all components.
- **Interoperability**:
  - Support PostgreSQL initially, with extension points for other databases.

---

## 3. Compliance & Security Requirements

- **Data Protection**:
  - AES-256 encryption at rest.
  - TLS 1.2+ for all in-transit data.
- **Access Control**:
  - OAuth 2.0 with JWT.
  - RBAC for sensitive operations.
- **Audit Logging**:
  - Store logs of queries, user actions, errors.
  - Ensure logs are immutable.
- **Regulatory Compliance**:
  - HIPAA & GDPR alignment.
  - Ensure patient-identifiable data masked where possible.

---

## 4. Technology Stack

### Frontend
- React.js
- Material-UI
- Redux Toolkit
- Axios for API calls

### Backend
- FastAPI (Python)
- SQLAlchemy
- Pandas, Pyreadstat (data ingestion)
- LangChain (LLM orchestration)
- PostgreSQL (RDS deployment)

### Deployment
- Docker for containerization
- GitHub Actions + Jenkins for CI/CD
- AWS RDS (PostgreSQL), Ubuntu servers

---

## 5. Testing & Validation

- **Unit Tests**:
  - Backend: Pytest
  - Frontend: Jest
- **Integration/E2E**:
  - Postman (API)
  - Cypress (UI)
- **Performance**:
  - Locust / JMeter load testing with 1M+ rows
- **Security**:
  - OWASP ZAP (web security scanning)
  - SonarQube (static code analysis)
- **Usability**:
  - Clinical researcher walkthroughs
  - Measure error rates & time-to-task

---

## 6. Deployment & Maintenance

- CI/CD pipeline with:
  - GitHub Actions for build/test
  - Jenkins for staging/production deploys
- Cloud-native deployment on AWS.
- Monitoring:
  - Log-based anomaly detection.
  - Alerts for suspicious query activity.
- Maintenance:
  - Regular security patches.
  - AI model updates.
  - Bug fixes & feature expansions.

---

## 7. Known Limitations / Challenges

- High GPU cost for LLM inference.
- Initial schema inference accuracy may require manual corrections.
- No direct EHR integration (focus on trial datasets).
- Limited support for advanced SQL chaining in first release.
