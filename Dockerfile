FROM continuumio/miniconda3:latest

COPY environment.yml /environment.yml
COPY requirements-dev.txt /requirements-dev.txt
RUN conda env create -f /environment.yml
# Build nutpie from source. `conda run` activates the environment so that the conda compilers are used.
ENV LIBCLANG_PATH="/opt/conda/envs/bayes_spec-dev/lib"
RUN conda run -n bayes_spec-dev pip install -r /requirements-dev.txt
ENV PATH="/opt/conda/envs/bayes_spec-dev/bin:$PATH"
ENV CONDA_DEFAULT_ENV="bayes_spec-dev"
RUN echo "conda activate bayes_spec-dev" >> ~/.bashrc
RUN pip install bayes_spec
