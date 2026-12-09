# GPU-профиль

`../k8s/gpu-job.yaml` — конфигурационное упражнение: оно запрашивает одну GPU, выбирает узел с меткой `accelerator=nvidia-gpu`, задаёт toleration и включает настройки RAPIDS Accelerator для Spark. Проверен синтаксис манифеста; GPU-под не запускался.

Для реального запуска понадобятся узел с NVIDIA GPU и драйвером, NVIDIA device plugin, соответствующие метка и taint, совместимые версии Spark/CUDA/RAPIDS, а также JAR RAPIDS Accelerator в classpath образа. Стандартный образ `apache/spark:3.5.5` сам по себе этот JAR не поставляет. Пока подходящего узла и device plugin нет, pod останется Pending; если принудительно запустить Spark с `spark.plugins=com.nvidia.spark.SQLPlugin` без JAR, он завершится с ошибкой загрузки класса, а не переключится автоматически на CPU.

Для CPU-фолбэка нужно отдельно убрать GPU request/limit, GPU nodeSelector/toleration и конфигурацию RAPIDS-плагина. Такая отдельная CPU-конфигурация существует для проверки Spark в `../k8s/spark-dynamic.yaml`. Этот профиль не доказывает ускорение на GPU и не является измерением цены или производительности GPU.
