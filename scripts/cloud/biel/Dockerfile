# Same-prefix conda snapshot: Ubuntu 24.04/x86_64, matching the source host.
# Pin this base to a digest when building on the chosen provider; record image ID.
FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libgomp1 libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /home/jubooz/anaconda3/envs/baukultur_vpr
ADD environment.tar.gz /home/jubooz/anaconda3/envs/baukultur_vpr/
ENV PATH=/home/jubooz/anaconda3/envs/baukultur_vpr/bin:$PATH
WORKDIR /work
# NVIDIA Container Toolkit supplies the HOST driver. Driver/GPU compatibility
# and CUDA numerics are checked on the destination, not inferred from an archive.
CMD ["python", "--version"]
