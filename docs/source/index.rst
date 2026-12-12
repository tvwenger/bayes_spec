bayes_spec
==========

``bayes_spec`` is a framework for user-defined, cloud-based models of astrophysical systems (e.g., the interstellar medium) that enables spectral line simulation and statistical inference. Built in the ``pymc`` `probabilistic programming library <https://www.pymc.io/welcome.html>`_, ``bayes_spec`` uses Monte Carlo Markov Chain techniques to fit user-defined models to data. The user-defined models can be a simple line profile (e.g., a Gaussian profile) or a complicated physical model. The models are "cloud-based", meaning there can be multiple "clouds" or "components" each with a unique set of the model parameters. ``bayes_spec`` includes algorithms to estimate the optimal number of components in a given dataset.

Useful information can be found in the `Github repository <https://github.com/tvwenger/bayes_spec>`_ and in the tutorials below.

============
Installation
============
.. code-block::
    
    conda create --name bayes_spec -c conda-forge "python=3.14" "pymc>=6" "rust>=1.89" graphviz pip
    conda activate bayes_spec
    pip install "nutpie @ git+https://github.com/tvwenger/nutpie.git@ae0b842da4d3aee8b840b76c30a722688a096e17"
    pip install "bayes_spec>=2"

``bayes_spec`` uses features of `nutpie <https://github.com/pymc-devs/nutpie>`_ that are not yet released, so ``nutpie`` must be built from source. This requires the Rust toolchain (installed above), a C/C++ compiler, ``clang``/``libclang``, and ``cmake``. Install the latter with your system package manager:

* Debian/Ubuntu: ``sudo apt install build-essential clang libclang-dev cmake``
* macOS: ``xcode-select --install`` (compilers and ``libclang``) and ``brew install cmake``

The build takes several minutes. If it fails with ``Unable to find libclang``, set ``LIBCLANG_PATH`` to the directory that contains ``libclang`` (e.g., ``export LIBCLANG_PATH=/usr/lib/llvm-18/lib``) and try again. Once a new version of ``nutpie`` is released, the ``pip install nutpie`` step will no longer be necessary. The ``graphviz`` package provides the Graphviz programs used to visualize models with ``model.graph()``.

``bayes_spec`` requires Python 3.12 or later, ``pymc`` version 6 or later, and ``arviz`` version 1.1 or later. Posterior samples (e.g., ``model.trace``) are `xarray.DataTree <https://docs.xarray.dev/en/stable/user-guide/hierarchical-data.html>`_ objects. Groups are accessed like ``model.trace.posterior`` or ``model.trace["solution_0"]``, and ArviZ functions select a group with the ``group`` argument (e.g., ``arviz.summary(model.trace, group="solution_0")``). If you need the older ``pymc`` 5 / ``arviz`` 0.x stack, install ``bayes_spec<2``.

.. toctree::
    :maxdepth: 2
    :caption: Guides:

    models
    tips

.. toctree::
   :maxdepth: 2
   :caption: Tutorials:

   notebooks/basic_tutorial
   notebooks/optimization
   notebooks/other_samplers

.. toctree::
   :maxdepth: 2
   :caption: API:
   
   modules