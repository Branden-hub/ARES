Getting started
===============

Installation
------------

.. code-block:: bash

   pip install poetry
   poetry install --with dev,docs

Running the user interface
--------------------------

.. code-block:: bash

   streamlit run app.py

Command-line usage
------------------

.. code-block:: bash

   poetry run ares --help

Configuration files and persisted data
--------------------------------------

Configuration templates live in :mod:`config`, while runtime data is written to the :mod:`data` directory. Refer to :mod:`ares.configuration` for more information on the configuration manager.
