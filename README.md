# AWS ML Pipeline - End-to-End Machine Learning System

![AWS](https://img.shields.io/badge/AWS-SageMaker-orange)
![Python](https://img.shields.io/badge/Python-3.8+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

Un pipeline completo de Machine Learning que integra **AWS S3**, **EC2**, y **SageMaker** para entrenamiento y predicción en producción, con una API REST construida con FastAPI.

## 📋 Tabla de Contenidos

- [Descripción del Proyecto](#descripción-del-proyecto)
- [Arquitectura](#arquitectura)
- [Características](#características)
- [Requisitos Previos](#requisitos-previos)
- [Estructura del Proyecto](#estructura-del-proyecto)
- [Instalación y Configuración](#instalación-y-configuración)
- [Uso](#uso)
- [API Endpoints](#api-endpoints)
- [Despliegue en Producción](#despliegue-en-producción)
- [Monitoreo y Logs](#monitoreo-y-logs)
- [Optimización de Costos](#optimización-de-costos)
- [Troubleshooting](#troubleshooting)
- [Contribuciones](#contribuciones)
- [Licencia](#licencia)

## 🎯 Descripción del Proyecto

Este proyecto implementa un pipeline end-to-end de Machine Learning en AWS que permite:

1. **Generación de datos**: Crear datasets sintéticos para entrenamiento
2. **Almacenamiento en S3**: Guardar datos, modelos y logs
3. **Entrenamiento en SageMaker**: Ejecutar jobs de entrenamiento con scikit-learn
4. **Despliegue de modelos**: Crear endpoints de inferencia en SageMaker
5. **API REST**: Servir predicciones a través de FastAPI en EC2
6. **Logging**: Registrar todas las predicciones en S3 para auditoría

## 🏗️ Arquitectura

```mermaid
graph TB
    subgraph "EC2 Instance"
        API[FastAPI Application]
        DataGen[Data Generator]
    end
    
    subgraph "AWS S3"
        S3Data[(Data Bucket)]
        S3Models[(Models Bucket)]
        S3Logs[(Logs Bucket)]
    end
    
    subgraph "AWS SageMaker"
        Training[Training Job]
        Endpoint[Inference Endpoint]
    end
    
    User[User/Client] -->|HTTP Requests| API
    
    API -->|1. Upload Data| S3Data
    API -->|2. Launch Training| Training
    Training -->|Read Data| S3Data
    Training -->|3. Save Model| S3Models
    API -->|4. Deploy Endpoint| Endpoint
    Endpoint -->|Load Model| S3Models
    API -->|5. Invoke Prediction| Endpoint
    API -->|6. Log Predictions| S3Logs
    
    DataGen -->|Generate Dataset| S3Data
    
    style API fill:#4CAF50
    style Training fill:#FF9800
    style Endpoint fill:#2196F3
    style S3Data fill:#9C27B0
    style S3Models fill:#9C27B0
    style S3Logs fill:#9C27B0
```

### Flujo de Trabajo

1. **Generación de Datos**: Se genera un dataset sintético y se sube a S3
2. **Entrenamiento**: Se lanza un job de entrenamiento en SageMaker que lee los datos de S3
3. **Almacenamiento del Modelo**: El modelo entrenado se guarda en S3
4. **Despliegue**: Se crea un endpoint de SageMaker para inferencia
5. **Predicción**: La API recibe requests, invoca el endpoint y devuelve predicciones
6. **Logging**: Cada predicción se registra en S3 para auditoría

## ✨ Características

- ✅ **Pipeline Completo**: Desde datos hasta predicciones en producción
- ✅ **Código Modular**: Arquitectura limpia y mantenible
- ✅ **Seguridad**: Uso de roles IAM, sin credenciales hardcodeadas
- ✅ **Configuración por Entorno**: Variables de entorno para diferentes ambientes
- ✅ **API REST**: Endpoints documentados con FastAPI
- ✅ **Logging Completo**: Todas las predicciones se guardan en S3
- ✅ **Manejo de Errores**: Validación y error handling robusto
- ✅ **Escalable**: Diseñado para producción en AWS

## 📦 Requisitos Previos

### AWS

1. **Cuenta de AWS** activa
2. **Instancia EC2** en ejecución (Amazon Linux 2 o Ubuntu recomendado)
3. **Bucket S3** creado para almacenar datos, modelos y logs
4. **Roles IAM** configurados:

   **EC2 Instance Role** con permisos para:
   - `s3:GetObject`, `s3:PutObject`, `s3:ListBucket`
   - `sagemaker:CreateTrainingJob`, `sagemaker:DescribeTrainingJob`
   - `sagemaker:CreateEndpoint`, `sagemaker:InvokeEndpoint`
   - `sagemaker:DescribeEndpoint`

   **SageMaker Execution Role** con permisos para:
   - `s3:GetObject`, `s3:PutObject`, `s3:ListBucket`
   - `sagemaker:CreateTrainingJob`, `sagemaker:CreateModel`
   - `logs:CreateLogGroup`, `logs:CreateLogStream`, `logs:PutLogEvents`

### Software

- Python 3.8 o superior
- pip (gestor de paquetes de Python)
- Git
- Acceso SSH a la instancia EC2

## 📁 Estructura del Proyecto

```
ML-Basic-AWS/
├── config/                      # Configuración
│   ├── __init__.py
│   ├── settings.py             # Settings centralizados
│   └── .env.example            # Template de variables de entorno
│
├── data/                       # Gestión de datos
│   ├── __init__.py
│   ├── generate_data.py        # Generador de datasets
│   └── s3_manager.py           # Utilidades S3
│
├── training/                   # Entrenamiento
│   ├── __init__.py
│   ├── train.py                # Script de entrenamiento SageMaker
│   └── sagemaker_launcher.py   # Lanzador de jobs
│
├── deployment/                 # Despliegue
│   ├── __init__.py
│   └── deploy_endpoint.py      # Despliegue de endpoints
│
├── api/                        # API REST
│   ├── __init__.py
│   ├── main.py                 # Aplicación FastAPI
│   ├── models.py               # Modelos Pydantic
│   └── logger.py               # Logger de predicciones
│
├── utils/                      # Utilidades
│   ├── __init__.py
│   └── aws_helpers.py          # Helpers de AWS SDK
│
├── docs/                       # Documentación
│   └── architecture.md         # Diagrama de arquitectura
│
├── requirements.txt            # Dependencias Python
├── README.md                   # Este archivo
└── .gitignore                  # Archivos ignorados por Git
```

## 🚀 Instalación y Configuración

### 1. Conectar a la Instancia EC2

```bash
ssh -i your-key.pem ec2-user@your-ec2-ip
```

### 2. Clonar el Repositorio

```bash
git clone https://github.com/your-username/ML-Basic-AWS.git
cd ML-Basic-AWS
```

### 3. Crear Entorno Virtual

```bash
python3 -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate
```

### 4. Instalar Dependencias

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Configurar Variables de Entorno

```bash
# Copiar el template
cp config/.env.example config/.env

# Editar con tus valores
nano config/.env
```

Configurar las siguientes variables:

```bash
# AWS Configuration
AWS_REGION=us-east-1
AWS_ACCOUNT_ID=123456789012

# S3 Bucket
S3_BUCKET_NAME=your-ml-pipeline-bucket

# SageMaker
SAGEMAKER_ROLE_ARN=arn:aws:iam::123456789012:role/SageMakerExecutionRole
SAGEMAKER_TRAINING_INSTANCE_TYPE=ml.m5.large
SAGEMAKER_ENDPOINT_INSTANCE_TYPE=ml.t2.medium
SAGEMAKER_ENDPOINT_NAME=ml-pipeline-endpoint

# API
API_HOST=0.0.0.0
API_PORT=8000
```

### 6. Verificar Configuración de AWS

```bash
# Verificar credenciales (debe usar el rol de EC2)
aws sts get-caller-identity

# Verificar acceso al bucket S3
aws s3 ls s3://your-ml-pipeline-bucket/
```

## 💻 Uso

### Opción 1: Usar la API REST (Recomendado)

#### 1. Iniciar el Servidor API

```bash
# Desde el directorio raíz del proyecto
python -m api.main

# O usando uvicorn directamente
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

La API estará disponible en `http://your-ec2-ip:8000`

#### 2. Verificar Health Check

```bash
curl http://localhost:8000/health
```

#### 3. Entrenar un Modelo

```bash
curl -X POST http://localhost:8000/train \
  -H "Content-Type: application/json" \
  -d '{
    "dataset_name": "training_data.csv",
    "hyperparameters": {
      "n-estimators": 100,
      "max-depth": 10
    },
    "wait": false
  }'
```

Respuesta:
```json
{
  "job_name": "ml-pipeline-training-20260114-123456",
  "status": "InProgress",
  "message": "Training job launched successfully",
  "data_location": "s3://your-bucket/data/training_data.csv",
  "timestamp": "2026-01-14T12:34:56"
}
```

#### 4. Verificar Estado del Entrenamiento

```bash
curl http://localhost:8000/status/ml-pipeline-training-20260114-123456
```

#### 5. Desplegar el Endpoint (después de que el entrenamiento complete)

```bash
# Desde Python
python -m deployment.deploy_endpoint --training-job ml-pipeline-training-20260114-123456
```

#### 6. Hacer Predicciones

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": [1.5, 2.3, 0.8, 1.2, 3.4, 2.1, 1.8, 0.9, 2.7, 1.3, 
                 0.5, 1.9, 2.8, 1.1, 0.7, 2.5, 1.6, 3.2, 0.4, 2.0]
  }'
```

Respuesta:
```json
{
  "prediction": 1,
  "probability": null,
  "endpoint_name": "ml-pipeline-endpoint",
  "timestamp": "2026-01-14T12:45:00",
  "log_location": "s3://your-bucket/logs/predictions/prediction_20260114_124500.json"
}
```

### Opción 2: Usar Scripts Individuales

#### Generar Dataset

```bash
python -m data.generate_data --samples 1000 --features 20 --output training_data.csv
```

#### Subir a S3

```python
from data.s3_manager import s3_manager
from pathlib import Path

s3_manager.upload_data_file(Path("data/training_data.csv"))
```

#### Lanzar Entrenamiento

```bash
python -m training.sagemaker_launcher --data-file training_data.csv --wait
```

#### Desplegar Endpoint

```bash
python -m deployment.deploy_endpoint --training-job <job-name>
```

## 📚 API Endpoints

### Documentación Interactiva

FastAPI genera documentación automática:

- **Swagger UI**: `http://your-ec2-ip:8000/docs`
- **ReDoc**: `http://your-ec2-ip:8000/redoc`

### Endpoints Disponibles

| Método | Endpoint | Descripción |
|--------|----------|-------------|
| GET | `/` | Información básica de la API |
| GET | `/health` | Health check |
| POST | `/train` | Lanzar job de entrenamiento |
| GET | `/status/{job_name}` | Estado del job de entrenamiento |
| POST | `/predict` | Hacer predicción |
| GET | `/endpoint/status` | Estado del endpoint de SageMaker |

## 🌐 Despliegue en Producción

### 1. Usar un Servidor ASGI de Producción

```bash
# Instalar gunicorn
pip install gunicorn

# Ejecutar con gunicorn
gunicorn api.main:app \
  --workers 4 \
  --worker-class uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8000 \
  --timeout 120
```

### 2. Configurar como Servicio Systemd

Crear `/etc/systemd/system/ml-api.service`:

```ini
[Unit]
Description=ML Pipeline API
After=network.target

[Service]
User=ec2-user
WorkingDirectory=/home/ec2-user/ML-Basic-AWS
Environment="PATH=/home/ec2-user/ML-Basic-AWS/venv/bin"
ExecStart=/home/ec2-user/ML-Basic-AWS/venv/bin/gunicorn api.main:app \
  --workers 4 \
  --worker-class uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8000

[Install]
WantedBy=multi-user.target
```

Habilitar y arrancar:

```bash
sudo systemctl enable ml-api
sudo systemctl start ml-api
sudo systemctl status ml-api
```

### 3. Configurar Nginx como Reverse Proxy

```nginx
server {
    listen 80;
    server_name your-domain.com;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

### 4. Configurar Security Groups

En AWS EC2, permitir tráfico en:
- Puerto 22 (SSH)
- Puerto 80 (HTTP)
- Puerto 443 (HTTPS, si usas SSL)
- Puerto 8000 (API, si no usas reverse proxy)

## 📊 Monitoreo y Logs

### CloudWatch Logs

Los logs de SageMaker se envían automáticamente a CloudWatch:

```bash
# Ver logs de training job
aws logs tail /aws/sagemaker/TrainingJobs --follow

# Ver logs de endpoint
aws logs tail /aws/sagemaker/Endpoints/ml-pipeline-endpoint --follow
```

### Logs de Predicciones en S3

Cada predicción se guarda en S3:

```bash
aws s3 ls s3://your-bucket/logs/predictions/
aws s3 cp s3://your-bucket/logs/predictions/prediction_20260114_124500.json -
```

### Métricas de SageMaker

Monitorear en la consola de AWS:
- Duración de training jobs
- Invocaciones del endpoint
- Latencia de predicciones
- Errores

## 💰 Optimización de Costos

### Recomendaciones

1. **Usar instancias apropiadas**:
   - Training: `ml.m5.large` para datasets pequeños
   - Endpoint: `ml.t2.medium` para tráfico bajo

2. **Eliminar endpoints cuando no se usen**:
   ```bash
   aws sagemaker delete-endpoint --endpoint-name ml-pipeline-endpoint
   ```

3. **Usar S3 Lifecycle Policies**:
   - Mover logs antiguos a S3 Glacier
   - Eliminar datos temporales después de 30 días

4. **Monitorear costos**:
   - AWS Cost Explorer
   - Configurar alertas de billing

### Costos Estimados (us-east-1)

- Training Job (ml.m5.large): ~$0.12/hora
- Endpoint (ml.t2.medium): ~$0.065/hora
- S3 Storage: ~$0.023/GB/mes
- Data Transfer: Varía según uso

## 🔧 Troubleshooting

### Error: "No AWS credentials found"

**Solución**: Verificar que la instancia EC2 tiene un rol IAM asignado:

```bash
aws sts get-caller-identity
```

### Error: "Access Denied to S3 bucket"

**Solución**: Verificar permisos del rol IAM de EC2:

```bash
aws s3 ls s3://your-bucket/
```

### Error: "Endpoint not found"

**Solución**: Verificar que el endpoint está desplegado:

```bash
aws sagemaker describe-endpoint --endpoint-name ml-pipeline-endpoint
```

### Training Job Falla

**Solución**: Revisar logs en CloudWatch:

```bash
aws logs tail /aws/sagemaker/TrainingJobs --follow
```

### API no responde

**Solución**: Verificar que el servidor está corriendo:

```bash
ps aux | grep uvicorn
netstat -tulpn | grep 8000
```

## 🤝 Contribuciones

Las contribuciones son bienvenidas. Por favor:

1. Fork el proyecto
2. Crea una rama para tu feature (`git checkout -b feature/AmazingFeature`)
3. Commit tus cambios (`git commit -m 'Add some AmazingFeature'`)
4. Push a la rama (`git push origin feature/AmazingFeature`)
5. Abre un Pull Request

## 📄 Licencia

Este proyecto está bajo la Licencia MIT. Ver el archivo `LICENSE` para más detalles.

## 👨‍💻 Autor

Desarrollado como proyecto de demostración de un pipeline completo de ML en AWS.

## 📞 Soporte

Para preguntas o issues, por favor abre un issue en GitHub.

---

**⚠️ Nota Importante**: Este proyecto es para fines educativos y de demostración. Asegúrate de revisar y ajustar las configuraciones de seguridad antes de usar en producción.
