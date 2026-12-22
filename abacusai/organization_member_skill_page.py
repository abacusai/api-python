from .agent_skill import AgentSkill
from .return_class import AbstractApiClass


class OrganizationMemberSkillPage(AbstractApiClass):
    """
    One page of the admin's listing of the skills the organization's members created.

    Args:
        client (ApiClient): An authenticated API Client instance
        totalCount (int): How many skills match in all, so a caller knows when `offset` has reached the end.
        othersCount (int): How many listed skills are not the caller's own, whatever the search.
        items (AgentSkill): The skills on this page, most recently changed first.
    """

    def __init__(self, client, totalCount=None, othersCount=None, items={}):
        super().__init__(client, None)
        self.total_count = totalCount
        self.others_count = othersCount
        self.items = client._build_class(AgentSkill, items)
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'total_count': repr(self.total_count),
            f'others_count': repr(self.others_count),
            f'items': repr(self.items),
        }
        class_name = "OrganizationMemberSkillPage"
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
            'total_count': self.total_count,
            'others_count': self.others_count,
            'items': self._get_attribute_as_dict(self.items),
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
