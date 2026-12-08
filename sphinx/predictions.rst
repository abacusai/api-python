Predictions
===========

.. container:: sdk-intro

   Send inference requests to a running deployment with
   :py:class:`PredictionClient <abacusai.prediction_client.PredictionClient>`.

.. contents:: On this page
   :local:
   :class: sdk-contents
   :backlinks: none

Make a prediction
-----------------

You'll need a deployment ID and a deployment token issued for its project.
See :ref:`how to manage prediction tokens <manage-prediction-tokens>`.

.. code-block:: python

   import os

   from abacusai import PredictionClient

   prediction = PredictionClient().predict(
       deployment_id=os.environ["ABACUS_DEPLOYMENT_ID"],
       deployment_token=os.environ["ABACUS_DEPLOYMENT_TOKEN"],
       query_data={"user_id": "example-user"},
   )
   print(prediction)

Replace ``user_id`` and its value with the input column and value expected
by your deployment.

Choose a prediction method
--------------------------

.. list-table::
   :header-rows: 1
   :class: sdk-methods

   * - Method
     - Use it to
   * - :py:meth:`predict() <abacusai.prediction_client.PredictionClient.predict>`
     - Request a prediction for one input.
   * - :py:meth:`predict_multiple() <abacusai.prediction_client.PredictionClient.predict_multiple>`
     - Request predictions for several inputs in one call.
   * - :py:meth:`predict_from_datasets() <abacusai.prediction_client.PredictionClient.predict_from_datasets>`
     - Supply input records grouped by dataset.
   * - :py:meth:`predict_raw() <abacusai.prediction_client.PredictionClient.predict_raw>`
     - Send a custom request body to a Plug and Play deployment.

Look up feature values
----------------------

Use :py:meth:`ApiClient.lookup_features() <abacusai.client.ApiClient.lookup_features>`
with an API key from the organization that owns the feature store deployment.
This lookup requires the API key even if you already have a deployment token.

See the full :py:class:`PredictionClient <abacusai.prediction_client.PredictionClient>`
reference for methods specific to your use case.
