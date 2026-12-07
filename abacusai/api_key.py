from .return_class import AbstractApiClass


class ApiKey(AbstractApiClass):
    """
    An API Key to authenticate requests to the Abacus.AI API

    Args:
        client (ApiClient): An authenticated API Client instance
        apiKeyId (str): The unique ID for the API key
        apiKey (str): The unique API key scoped to a specific organization. Value will be partially obscured.
        apiKeySuffix (str): The last 4 characters of the API key.
        tag (str): A user-friendly tag for the API key.
        type (str): The type of the API key, either 'default', 'code-llm', 'terminal', or 'computer-use'.
        createdAt (str): The timestamp when the API key was created.
        expiresAt (str): The timestamp when the API key will expire.
        isExpired (bool): Whether the API key has expired.
        logRequests (bool): Whether RouteLLM API calls made with the key are recorded for the organization's activity log export.
        ownerEmail (str): The email of the key's owner; only in an administrator's listing of the organization's keys.
        systemCreated (bool): Whether the platform created the key (the agent's and deployed apps' keys); only in that listing.
        projectIds (list): The projects the key is limited to; absent when the key has no project limit.
        deploymentIds (list): The deployments the key is limited to; absent when the key has no deployment limit.
    """

    def __init__(
        self,
        client,
        apiKeyId=None,
        apiKey=None,
        apiKeySuffix=None,
        tag=None,
        type=None,
        createdAt=None,
        expiresAt=None,
        isExpired=None,
        logRequests=None,
        ownerEmail=None,
        systemCreated=None,
        projectIds=None,
        deploymentIds=None,
    ):
        super().__init__(client, apiKeyId)
        self.api_key_id = apiKeyId
        self.api_key = apiKey
        self.api_key_suffix = apiKeySuffix
        self.tag = tag
        self.type = type
        self.created_at = createdAt
        self.expires_at = expiresAt
        self.is_expired = isExpired
        self.log_requests = logRequests
        self.owner_email = ownerEmail
        self.system_created = systemCreated
        self.project_ids = projectIds
        self.deployment_ids = deploymentIds
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'api_key_id': repr(self.api_key_id),
            f'api_key': repr(self.api_key),
            f'api_key_suffix': repr(self.api_key_suffix),
            f'tag': repr(self.tag),
            f'type': repr(self.type),
            f'created_at': repr(self.created_at),
            f'expires_at': repr(self.expires_at),
            f'is_expired': repr(self.is_expired),
            f'log_requests': repr(self.log_requests),
            f'owner_email': repr(self.owner_email),
            f'system_created': repr(self.system_created),
            f'project_ids': repr(self.project_ids),
            f'deployment_ids': repr(self.deployment_ids),
        }
        class_name = "ApiKey"
        repr_str = ',\n  '.join(
            [
                f'{key}={value}'
                for key, value in repr_dict.items()
                if getattr(self, key, None) is not None and key not in self.deprecated_keys
            ]
        )
        return f"{class_name}({repr_str})"

    def to_dict(self):
        """
        Get a dict representation of the parameters in this class

        Returns:
            dict: The dict value representation of the class parameters
        """
        resp = {
            'api_key_id': self.api_key_id,
            'api_key': self.api_key,
            'api_key_suffix': self.api_key_suffix,
            'tag': self.tag,
            'type': self.type,
            'created_at': self.created_at,
            'expires_at': self.expires_at,
            'is_expired': self.is_expired,
            'log_requests': self.log_requests,
            'owner_email': self.owner_email,
            'system_created': self.system_created,
            'project_ids': self.project_ids,
            'deployment_ids': self.deployment_ids,
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}

    def delete(self):
        """
        Delete a specified API key.

        An administrator may revoke any key of the organization, the platform's own keys included; everyone else only
        their own. Deleting the key a deployed agent or app signs its calls with breaks that app until it gets a new key.

        Deliberately not behind disable_for_self_serve_org: revoking a key only removes access, and the desktop,
        terminal and system key types a self-serve organization can hold are created on paths that never require
        API metering, so gating the revoke left those keys listed (list_organization_api_keys is ungated for
        administrators) but impossible to delete without first turning a billing feature on.


        Args:
            api_key_id (str): The ID of the API key to delete.
        """
        return self.client.delete_api_key(self.api_key_id)
