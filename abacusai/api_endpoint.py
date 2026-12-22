from .return_class import AbstractApiClass


class ApiEndpoint(AbstractApiClass):
    """
    An collection of endpoints which can be used to make requests to, such as api calls or predict calls

    Args:
        client (ApiClient): An authenticated API Client instance
        apiEndpoint (str): The URI that can be used to make API calls
        predictEndpoint (str): The URI that can be used to make predict calls against Deployments
        proxyEndpoint (str): The URI that can be used to make proxy server calls
        llmEndpoint (str): The URI that can be used to make llm api calls
        externalChatEndpoint (str): The URI that can be used to access the external chat
        dashboardEndpoint (str):  The URI that the external chat will use to go back to the dashboard
        hostingDomain (str): The domain for hosted app deployments
        publicHostingDomain (str): The domain for publicly hosted app deployments
        expLi (str): The active logged-in experiment arm for the current org, if any.
        userPreferences (dict): The requesting user's preferences for the active organization (e.g. chatLLM.HOMEPAGE_TILES_COLLAPSED), surfaced here so preference-driven UI state is known at first paint.
        langRevert (str): lang_revert coin toss: the stored chatLLM.UI_LANGUAGE the UI must put back on English for this org, if any.
        docVersionHistory (bool): doc_version_history coin toss: whether this org is on the treatment arm (xlsx / pptx version history UI).
    """

    def __init__(
        self,
        client,
        apiEndpoint=None,
        predictEndpoint=None,
        proxyEndpoint=None,
        llmEndpoint=None,
        externalChatEndpoint=None,
        dashboardEndpoint=None,
        hostingDomain=None,
        publicHostingDomain=None,
        expLi=None,
        userPreferences=None,
        langRevert=None,
        docVersionHistory=None,
    ):
        super().__init__(client, None)
        self.api_endpoint = apiEndpoint
        self.predict_endpoint = predictEndpoint
        self.proxy_endpoint = proxyEndpoint
        self.llm_endpoint = llmEndpoint
        self.external_chat_endpoint = externalChatEndpoint
        self.dashboard_endpoint = dashboardEndpoint
        self.hosting_domain = hostingDomain
        self.public_hosting_domain = publicHostingDomain
        self.exp_li = expLi
        self.user_preferences = userPreferences
        self.lang_revert = langRevert
        self.doc_version_history = docVersionHistory
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'api_endpoint': repr(self.api_endpoint),
            f'predict_endpoint': repr(self.predict_endpoint),
            f'proxy_endpoint': repr(self.proxy_endpoint),
            f'llm_endpoint': repr(self.llm_endpoint),
            f'external_chat_endpoint': repr(self.external_chat_endpoint),
            f'dashboard_endpoint': repr(self.dashboard_endpoint),
            f'hosting_domain': repr(self.hosting_domain),
            f'public_hosting_domain': repr(self.public_hosting_domain),
            f'exp_li': repr(self.exp_li),
            f'user_preferences': repr(self.user_preferences),
            f'lang_revert': repr(self.lang_revert),
            f'doc_version_history': repr(self.doc_version_history),
        }
        class_name = "ApiEndpoint"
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
            'api_endpoint': self.api_endpoint,
            'predict_endpoint': self.predict_endpoint,
            'proxy_endpoint': self.proxy_endpoint,
            'llm_endpoint': self.llm_endpoint,
            'external_chat_endpoint': self.external_chat_endpoint,
            'dashboard_endpoint': self.dashboard_endpoint,
            'hosting_domain': self.hosting_domain,
            'public_hosting_domain': self.public_hosting_domain,
            'exp_li': self.exp_li,
            'user_preferences': self.user_preferences,
            'lang_revert': self.lang_revert,
            'doc_version_history': self.doc_version_history,
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
