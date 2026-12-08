.. _abacus-ai-api-client-pydocs:

Abacus.AI Python SDK
====================

.. container:: sdk-intro

   Use Python to work with Abacus.AI projects, manage deployments, and run predictions.

Quickstart
----------

Install the SDK and set ``ABACUS_API_KEY`` in your environment.

.. code-block:: bash

   python -m pip install abacusai

Then list the projects in your organization.

.. code-block:: python

   from abacusai import ApiClient

   client = ApiClient()
   for project in client.list_projects():
       print(project.name)

See :py:meth:`list_projects() <abacusai.client.ReadOnlyClient.list_projects>`
for pagination and return types.

Deployments and predictions
---------------------------

.. container:: sdk-cards

   .. container:: sdk-card

      :doc:`Manage deployments <deployments>`

      Find, create, update, or start deployments with an API key.

   .. container:: sdk-card

      :doc:`Run predictions <predictions>`

      Send prediction requests to a deployment with a project-scoped token.

.. _indices:

API reference
-------------

* :py:class:`ApiClient <abacusai.client.ApiClient>` for project and resource management
* :py:class:`PredictionClient <abacusai.prediction_client.PredictionClient>` for inference
* :ref:`Alphabetical API index <genindex>` and :ref:`Python module index <modindex>`

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: SDK guide

   deployments
   predictions

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Reference

   Package reference <autoapi/abacusai/index>
