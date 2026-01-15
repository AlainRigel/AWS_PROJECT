# Arquitectura del Sistema - AWS ML Pipeline

## Diagrama de Arquitectura Detallado

```mermaid
graph TB
    subgraph "Cliente"
        User[Usuario/Aplicación]
    end
    
    subgraph "EC2 Instance - Application Layer"
        API[FastAPI REST API<br/>Port 8000]
        DataGen[Data Generator<br/>Synthetic Datasets]
        S3Mgr[S3 Manager<br/>Upload/Download]
        Logger[Prediction Logger<br/>Async Logging]
    end
    
    subgraph "AWS S3 - Storage Layer"
        S3Data[("Data Bucket<br/>📁 data/")]
        S3Models[("Models Bucket<br/>📁 models/")]
        S3Logs[("Logs Bucket<br/>📁 logs/predictions/")]
    end
    
    subgraph "AWS SageMaker - ML Layer"
        Training["Training Job<br/>🔧 SKLearn Estimator<br/>Instance: ml.m5.large"]
        Endpoint["Inference Endpoint<br/>🚀 Real-time Predictions<br/>Instance: ml.t2.medium"]
    end
    
    subgraph "AWS IAM - Security Layer"
        EC2Role["EC2 Instance Role<br/>✓ S3 Access<br/>✓ SageMaker Access"]
        SMRole["SageMaker Execution Role<br/>✓ S3 Access<br/>✓ Training Jobs<br/>✓ Endpoints"]
    end
    
    subgraph "AWS CloudWatch - Monitoring"
        CWLogs["CloudWatch Logs<br/>📊 Training Logs<br/>📊 Endpoint Logs"]
        CWMetrics["CloudWatch Metrics<br/>📈 Invocations<br/>📈 Latency"]
    end
    
    %% User Interactions
    User -->|1. POST /train| API
    User -->|2. POST /predict| API
    User -->|3. GET /status| API
    
    %% Data Flow - Training
    API -->|Generate Dataset| DataGen
    DataGen -->|Create CSV| S3Mgr
    S3Mgr -->|Upload| S3Data
    API -->|Launch Training Job| Training
    Training -->|Read Data| S3Data
    Training -->|Save Model Artifacts| S3Models
    Training -->|Send Logs| CWLogs
    
    %% Data Flow - Deployment
    API -->|Deploy Model| Endpoint
    Endpoint -->|Load Model| S3Models
    Endpoint -->|Send Metrics| CWMetrics
    
    %% Data Flow - Prediction
    API -->|Invoke Endpoint| Endpoint
    Endpoint -->|Return Prediction| API
    API -->|Log Prediction| Logger
    Logger -->|Async Upload| S3Logs
    
    %% Security
    API -.->|Assumes| EC2Role
    Training -.->|Assumes| SMRole
    Endpoint -.->|Assumes| SMRole
    
    %% Styling
    style API fill:#4CAF50,stroke:#2E7D32,stroke-width:3px
    style Training fill:#FF9800,stroke:#E65100,stroke-width:3px
    style Endpoint fill:#2196F3,stroke:#0D47A1,stroke-width:3px
    style S3Data fill:#9C27B0,stroke:#4A148C,stroke-width:2px
    style S3Models fill:#9C27B0,stroke:#4A148C,stroke-width:2px
    style S3Logs fill:#9C27B0,stroke:#4A148C,stroke-width:2px
    style EC2Role fill:#FFC107,stroke:#F57F17,stroke-width:2px
    style SMRole fill:#FFC107,stroke:#F57F17,stroke-width:2px
```

## Componentes del Sistema

### 1. Application Layer (EC2)

#### FastAPI REST API
- **Propósito**: Punto de entrada para todas las operaciones del pipeline
- **Endpoints**:
  - `POST /train`: Lanza jobs de entrenamiento
  - `POST /predict`: Realiza predicciones en tiempo real
  - `GET /status/{job_name}`: Consulta estado de training jobs
  - `GET /health`: Health check del servicio
  - `GET /endpoint/status`: Estado del endpoint de SageMaker

#### Data Generator
- **Propósito**: Genera datasets sintéticos para entrenamiento
- **Características**:
  - Datasets de clasificación con scikit-learn
  - Configurable: número de muestras, features, clases
  - Exporta a CSV

#### S3 Manager
- **Propósito**: Gestiona todas las operaciones con S3
- **Operaciones**:
  - Upload de datos y logs
  - Download de modelos
  - Verificación de buckets

#### Prediction Logger
- **Propósito**: Registra todas las predicciones para auditoría
- **Características**:
  - Logging asíncrono (no bloquea la API)
  - Formato JSON estructurado
  - Almacenamiento en S3

### 2. Storage Layer (S3)

#### Data Bucket (`s3://bucket/data/`)
- Almacena datasets de entrenamiento
- Formato: CSV
- Acceso: SageMaker Training Jobs

#### Models Bucket (`s3://bucket/models/`)
- Almacena modelos entrenados (artifacts)
- Formato: tar.gz con model.joblib
- Acceso: SageMaker Endpoints

#### Logs Bucket (`s3://bucket/logs/predictions/`)
- Almacena logs de predicciones
- Formato: JSON
- Estructura:
  ```json
  {
    "timestamp": "2026-01-14T12:34:56",
    "endpoint_name": "ml-pipeline-endpoint",
    "features": [1.5, 2.3, ...],
    "prediction": 1,
    "probability": [0.2, 0.8]
  }
  ```

### 3. ML Layer (SageMaker)

#### Training Job
- **Framework**: Scikit-learn 1.2-1
- **Instance Type**: ml.m5.large (configurable)
- **Input**: Datos desde S3
- **Output**: Modelo entrenado en S3
- **Algoritmo**: Random Forest Classifier
- **Métricas**: Accuracy, Classification Report, Confusion Matrix

#### Inference Endpoint
- **Framework**: Scikit-learn 1.2-1
- **Instance Type**: ml.t2.medium (configurable)
- **Input**: JSON con features
- **Output**: Predicción (clase)
- **Latencia**: ~100-200ms (típica)

### 4. Security Layer (IAM)

#### EC2 Instance Role
Permisos necesarios:
```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "s3:GetObject",
        "s3:PutObject",
        "s3:ListBucket"
      ],
      "Resource": [
        "arn:aws:s3:::your-bucket/*",
        "arn:aws:s3:::your-bucket"
      ]
    },
    {
      "Effect": "Allow",
      "Action": [
        "sagemaker:CreateTrainingJob",
        "sagemaker:DescribeTrainingJob",
        "sagemaker:CreateEndpoint",
        "sagemaker:DescribeEndpoint",
        "sagemaker:InvokeEndpoint"
      ],
      "Resource": "*"
    }
  ]
}
```

#### SageMaker Execution Role
Permisos necesarios:
```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "s3:GetObject",
        "s3:PutObject",
        "s3:ListBucket"
      ],
      "Resource": [
        "arn:aws:s3:::your-bucket/*",
        "arn:aws:s3:::your-bucket"
      ]
    },
    {
      "Effect": "Allow",
      "Action": [
        "logs:CreateLogGroup",
        "logs:CreateLogStream",
        "logs:PutLogEvents"
      ],
      "Resource": "*"
    }
  ]
}
```

### 5. Monitoring Layer (CloudWatch)

#### CloudWatch Logs
- **Training Jobs**: `/aws/sagemaker/TrainingJobs`
- **Endpoints**: `/aws/sagemaker/Endpoints/{endpoint-name}`
- **Retención**: 7 días (configurable)

#### CloudWatch Metrics
- **Invocations**: Número de llamadas al endpoint
- **ModelLatency**: Tiempo de inferencia
- **Overhead Latency**: Overhead de SageMaker
- **4XXErrors**: Errores del cliente
- **5XXErrors**: Errores del servidor

## Flujo de Datos Detallado

### Flujo de Entrenamiento

```
1. Usuario → POST /train
   ↓
2. API → Genera/Verifica Dataset
   ↓
3. API → Upload a S3 (data/)
   ↓
4. API → Lanza Training Job en SageMaker
   ↓
5. SageMaker → Lee datos de S3
   ↓
6. SageMaker → Entrena modelo (Random Forest)
   ↓
7. SageMaker → Guarda modelo en S3 (models/)
   ↓
8. SageMaker → Envía logs a CloudWatch
   ↓
9. API → Retorna job_name y status
```

### Flujo de Despliegue

```
1. Usuario → Ejecuta deploy_endpoint.py
   ↓
2. Script → Obtiene model artifacts de S3
   ↓
3. Script → Crea SageMaker Endpoint
   ↓
4. SageMaker → Descarga modelo de S3
   ↓
5. SageMaker → Inicializa endpoint (InService)
   ↓
6. Endpoint → Listo para predicciones
```

### Flujo de Predicción

```
1. Usuario → POST /predict
   ↓
2. API → Valida input (Pydantic)
   ↓
3. API → Verifica endpoint status
   ↓
4. API → Invoca SageMaker Endpoint
   ↓
5. Endpoint → Realiza predicción
   ↓
6. Endpoint → Retorna resultado
   ↓
7. API → Log asíncrono a S3
   ↓
8. API → Retorna predicción al usuario
```

## Consideraciones de Diseño

### Escalabilidad
- **Horizontal**: Múltiples instancias EC2 detrás de un Load Balancer
- **Vertical**: Aumentar instance types de SageMaker
- **Auto-scaling**: Configurar auto-scaling para endpoints

### Alta Disponibilidad
- **Multi-AZ**: Desplegar EC2 en múltiples AZs
- **Endpoint Redundancy**: Múltiples instancias del endpoint
- **S3 Replication**: Cross-region replication para datos críticos

### Seguridad
- **No Hardcoded Credentials**: Uso exclusivo de IAM roles
- **Encryption**: S3 encryption at rest
- **VPC**: Endpoints privados de SageMaker
- **Security Groups**: Restricción de puertos

### Monitoreo
- **CloudWatch Alarms**: Alertas en errores y latencia
- **X-Ray**: Tracing distribuido (opcional)
- **Custom Metrics**: Métricas de negocio

## Costos Estimados

| Componente | Tipo | Costo/Hora | Costo/Mes (24/7) |
|------------|------|------------|------------------|
| EC2 (t2.medium) | Compute | $0.0464 | ~$34 |
| SageMaker Training (ml.m5.large) | Compute | $0.115 | Por uso |
| SageMaker Endpoint (ml.t2.medium) | Compute | $0.065 | ~$47 |
| S3 Storage | Storage | - | $0.023/GB |
| Data Transfer | Network | - | Variable |

**Total estimado**: ~$81/mes + costos de training jobs y storage

## Próximos Pasos

1. **Implementar CI/CD**: GitHub Actions o AWS CodePipeline
2. **Agregar Tests**: Unit tests y integration tests
3. **Monitoring Avanzado**: Dashboards en CloudWatch o Grafana
4. **Model Versioning**: MLflow o SageMaker Model Registry
5. **A/B Testing**: Múltiples endpoints para comparar modelos
6. **Batch Predictions**: SageMaker Batch Transform
7. **Feature Store**: SageMaker Feature Store para features compartidas
