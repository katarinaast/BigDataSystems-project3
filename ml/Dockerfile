FROM apache/spark:3.5.1

USER root

RUN python3 -m pip install --no-cache-dir numpy

ENV PYSPARK_PYTHON=python3
ENV PYSPARK_DRIVER_PYTHON=python3

WORKDIR /app
COPY train_model.py /app/train_model.py

CMD ["/opt/spark/bin/spark-submit", "--master", "spark://spark-master:7077", "--conf", "spark.executor.cores=4", "--conf", "spark.executor.memory=2g", "--conf", "spark.driver.memory=2g", "--conf", "spark.sql.warehouse.dir=/tmp", "--conf", "spark.local.dir=/tmp", "/app/train_model.py", "--algo", "gbt", "--cv_folds", "3", "--cv_parallelism", "2"]
