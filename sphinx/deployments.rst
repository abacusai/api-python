Deployments
===========

.. container:: sdk-intro

   Use :py:class:`ApiClient <abacusai.client.ApiClient>` with an API key to
   manage the model and feature group deployments in a project.

.. contents:: On this page
   :local:
   :class: sdk-contents
   :backlinks: none

Find a deployment
-----------------

Use a project ID to find available deployments and inspect their status.

.. code-block:: python

   import os

   from abacusai import ApiClient

   client = ApiClient()
   for deployment in client.list_deployments(project_id=os.environ["ABACUS_PROJECT_ID"]):
       print(deployment.deployment_id, deployment.name, deployment.status)

.. list-table::
   :header-rows: 1
   :class: sdk-methods

   * - Method
     - Use it to
   * - :py:meth:`list_deployments() <abacusai.client.ReadOnlyClient.list_deployments>`
     - Find deployments in a project.
   * - :py:meth:`describe_deployment() <abacusai.client.ReadOnlyClient.describe_deployment>`
     - Fetch one deployment by ID.
   * - :py:meth:`get_deployment_statistics_over_time() <abacusai.client.ReadOnlyClient.get_deployment_statistics_over_time>`
     - Review request counts and latency over time.

Manage the deployment
---------------------

.. list-table::
   :header-rows: 1
   :class: sdk-methods

   * - Method
     - Use it to
   * - :py:meth:`create_deployment() <abacusai.client.ApiClient.create_deployment>`
     - Deploy a model or feature group.
   * - :py:meth:`update_deployment() <abacusai.client.ApiClient.update_deployment>`
     - Update deployment settings.
   * - :py:meth:`set_deployment_model_version() <abacusai.client.ApiClient.set_deployment_model_version>`
     - Switch the model version serving requests.
   * - :py:meth:`start_deployment() <abacusai.client.ApiClient.start_deployment>`
     - Start serving requests.
   * - :py:meth:`stop_deployment() <abacusai.client.ApiClient.stop_deployment>`
     - Take the deployment offline.
   * - :py:meth:`delete_deployment() <abacusai.client.ApiClient.delete_deployment>`
     - Remove the deployment.

Work with the response
----------------------

``describe_deployment()`` and ``create_deployment()`` return a
:py:class:`Deployment <abacusai.deployment.Deployment>`. Use its
:py:attr:`deployment_id <abacusai.deployment.Deployment.deployment_id>`,
:py:attr:`status <abacusai.deployment.Deployment.status>`, and
:py:attr:`model_version <abacusai.deployment.Deployment.model_version>`
to identify the deployment and inspect its current state.
Call :py:meth:`wait_for_deployment() <abacusai.deployment.Deployment.wait_for_deployment>`
after starting a deployment if your workflow needs to wait for it to finish deploying.

.. _manage-prediction-tokens:

Manage prediction tokens
------------------------

Use an API key to manage project-scoped deployment tokens. Pass a token to
the prediction methods in :doc:`predictions`.

.. list-table::
   :header-rows: 1
   :class: sdk-methods

   * - Method
     - Use it to
   * - :py:meth:`create_deployment_token() <abacusai.client.ApiClient.create_deployment_token>`
     - Issue a prediction token for a project.
   * - :py:meth:`list_deployment_tokens() <abacusai.client.ReadOnlyClient.list_deployment_tokens>`
     - Review a project's deployment tokens.
   * - :py:meth:`delete_deployment_token() <abacusai.client.ApiClient.delete_deployment_token>`
     - Revoke a token.
