from .return_class import AbstractApiClass


class WebAppDomain(AbstractApiClass):
    """
    Web App Domain

    Args:
        client (ApiClient): An authenticated API Client instance
        webAppDomainId (id): The ID of the web app domain
        hostname (str): The hostname of the web app domain
        domainType (str): The type of the web app domain
        lifecycle (str): The lifecycle of the web app domain
        nameservers (list): The nameservers of the web app domain
        dnsRecords (list): The DNS records of the web app domain
        alternateDnsRecords (list): Equivalent CNAME records a user may add instead of the A records in dns_records (computed at read time, never stored)
        metadata (dict): The metadata of the web app domain
        isRootDomain (bool): Whether the web app domain is a root domain
        isDeployed (bool): Whether the web app domain is deployed
        targetPersonalAgentComputerId (id): The Supercomputer VM this domain routes to (null when serving hosted apps)
        targetUserId (id): The user who owns the target Supercomputer VM
    """

    def __init__(
        self,
        client,
        webAppDomainId=None,
        hostname=None,
        domainType=None,
        lifecycle=None,
        nameservers=None,
        dnsRecords=None,
        alternateDnsRecords=None,
        metadata=None,
        isRootDomain=None,
        isDeployed=None,
        targetPersonalAgentComputerId=None,
        targetUserId=None,
    ):
        super().__init__(client, webAppDomainId)
        self.web_app_domain_id = webAppDomainId
        self.hostname = hostname
        self.domain_type = domainType
        self.lifecycle = lifecycle
        self.nameservers = nameservers
        self.dns_records = dnsRecords
        self.alternate_dns_records = alternateDnsRecords
        self.metadata = metadata
        self.is_root_domain = isRootDomain
        self.is_deployed = isDeployed
        self.target_personal_agent_computer_id = targetPersonalAgentComputerId
        self.target_user_id = targetUserId
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'web_app_domain_id': repr(self.web_app_domain_id),
            f'hostname': repr(self.hostname),
            f'domain_type': repr(self.domain_type),
            f'lifecycle': repr(self.lifecycle),
            f'nameservers': repr(self.nameservers),
            f'dns_records': repr(self.dns_records),
            f'alternate_dns_records': repr(self.alternate_dns_records),
            f'metadata': repr(self.metadata),
            f'is_root_domain': repr(self.is_root_domain),
            f'is_deployed': repr(self.is_deployed),
            f'target_personal_agent_computer_id': repr(self.target_personal_agent_computer_id),
            f'target_user_id': repr(self.target_user_id),
        }
        class_name = "WebAppDomain"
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
            'web_app_domain_id': self.web_app_domain_id,
            'hostname': self.hostname,
            'domain_type': self.domain_type,
            'lifecycle': self.lifecycle,
            'nameservers': self.nameservers,
            'dns_records': self.dns_records,
            'alternate_dns_records': self.alternate_dns_records,
            'metadata': self.metadata,
            'is_root_domain': self.is_root_domain,
            'is_deployed': self.is_deployed,
            'target_personal_agent_computer_id': self.target_personal_agent_computer_id,
            'target_user_id': self.target_user_id,
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
