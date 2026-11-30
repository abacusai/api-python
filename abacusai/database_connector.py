from .return_class import AbstractApiClass


class DatabaseConnector(AbstractApiClass):
    """
    A connector to an external service

    Args:
        client (ApiClient): An authenticated API Client instance
        databaseConnectorId (str): A unique string identifier for the connection.
        service (str): An enum string indicating the service this connection connects to.
        name (str): A user-friendly name for the service.
        status (str): The status of the database connector.
        auth (dict): Non-secret connection information for this connector.
        createdAt (str): The ISO-8601 string indicating when the API key was created.
        createdBy (str): The email of the user who created this connector.
        configOnly (bool): Whether this is a config-only connector.
        baseConnector (str): The hashed ID of the config connector this user connector is based on (for config connector flows)
    """

    def __init__(
        self,
        client,
        databaseConnectorId=None,
        service=None,
        name=None,
        status=None,
        auth=None,
        createdAt=None,
        createdBy=None,
        configOnly=None,
        baseConnector=None,
    ):
        super().__init__(client, databaseConnectorId)
        self.database_connector_id = databaseConnectorId
        self.service = service
        self.name = name
        self.status = status
        self.auth = auth
        self.created_at = createdAt
        self.created_by = createdBy
        self.config_only = configOnly
        self.base_connector = baseConnector
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'database_connector_id': repr(self.database_connector_id),
            f'service': repr(self.service),
            f'name': repr(self.name),
            f'status': repr(self.status),
            f'auth': repr(self.auth),
            f'created_at': repr(self.created_at),
            f'created_by': repr(self.created_by),
            f'config_only': repr(self.config_only),
            f'base_connector': repr(self.base_connector),
        }
        class_name = "DatabaseConnector"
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
            'database_connector_id': self.database_connector_id,
            'service': self.service,
            'name': self.name,
            'status': self.status,
            'auth': self.auth,
            'created_at': self.created_at,
            'created_by': self.created_by,
            'config_only': self.config_only,
            'base_connector': self.base_connector,
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}

    def list_objects(self, fetch_raw_data: bool = False):
        """
        Lists querable objects in the database connector.

        Args:
            fetch_raw_data (bool): If true, return unfiltered objects.
        """
        return self.client.list_database_connector_objects(self.database_connector_id, fetch_raw_data)

    def get_object_schema(self, object_name: str, fetch_raw_data: bool = False):
        """
        Get the schema of an object in an database connector.

        Args:
            object_name (str): Unique identifier for the object in the external system.
            fetch_raw_data (bool): If true, return unfiltered list of columns.

        Returns:
            DatabaseConnectorSchema: The schema of the object.
        """
        return self.client.get_database_connector_object_schema(self.database_connector_id, object_name, fetch_raw_data)

    def rename(self, name: str):
        """
        Renames a Database Connector

        Args:
            name (str): The new name for the Database Connector.
        """
        return self.client.rename_database_connector(self.database_connector_id, name)

    def verify(self):
        """
        Checks if Abacus.AI can access the specified database.

        Args:
            database_connector_id (str): Unique string identifier for the database connector.
        """
        return self.client.verify_database_connector(self.database_connector_id)

    def delete(self):
        """
        Delete a database connector.

        Args:
            database_connector_id (str): The unique identifier for the database connector.
        """
        return self.client.delete_database_connector(self.database_connector_id)

    def query(self, query: str):
        """
        Runs a query in the specified database connector.

        Args:
            query (str): The query to be run in the database connector.
        """
        return self.client.query_database_connector(self.database_connector_id, query)

    def query_datallm(self, query: str, role: str = None):
        """
        Runs a read-only query in the specified database connector. This API is specifically designed for DataLLM

        and enforces read-only access with user-specific access control.


        Args:
            query (str): The query to be run in the database connector (must be read-only).
            role (str): User-level Snowflake connections only: the role to run the query as. Defaults to the role the connection logs in as (the organization's Snowflake connector role, or the user's default role).
        """
        return self.client.query_database_connector_datallm(self.database_connector_id, query, role)

    def get_auth(self):
        """
        Get the authentication details for a given database connector.

        Args:
            database_connector_id (str): The unique ID associated with the database connector.

        Returns:
            DatabaseConnector: The database connector with the authentication details.
        """
        return self.client.get_database_connector_auth(self.database_connector_id)
