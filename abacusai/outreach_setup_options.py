from .return_class import AbstractApiClass


class OutreachSetupOptions(AbstractApiClass):
    """
    What the new-company form of Outreach offers before a company exists (cluster_proxy/app/public/outreach.py).

    Args:
        client (ApiClient): An authenticated API Client instance
        customerOptions (dict): The choices for customers: industries, regions, each a list of {id, label}.
        sourceCatalog (list): What can be connected: type, name, group, connectorService, synced.
    """

    def __init__(self, client, customerOptions=None, sourceCatalog=None):
        super().__init__(client, None)
        self.customer_options = customerOptions
        self.source_catalog = sourceCatalog
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {f'customer_options': repr(self.customer_options), f'source_catalog': repr(self.source_catalog)}
        class_name = "OutreachSetupOptions"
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
        resp = {'customer_options': self.customer_options, 'source_catalog': self.source_catalog}
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
