FROM apache/spark:3.5.1
USER root
RUN python3 -m pip install --no-cache-dir numpy
ENV PYSPARK_PYTHON=python3
ENV PYSPARK_DRIVER_PYTHON=python3
WORKDIR /app
COPY stream_predict.py /app/stream_predict.py
CMD ["/opt/spark/bin/spark-submit","--master","spark://spark-master:7077","--packages","org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1","--conf","spark.executor.cores=2","--conf","spark.executor.memory=2g","--conf","spark.driver.memory=2g","--conf","spark.sql.warehouse.dir=/tmp","--conf","spark.local.dir=/tmp","--conf","spark.sql.shuffle.partitions=8","/app/stream_predict.py","--starting_offsets","earliest"]
