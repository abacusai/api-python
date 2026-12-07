from .return_class import AbstractApiClass


class OrganizationExternalApplicationSettings(AbstractApiClass):
    """
    The External Application Settings for an Organization.

    Args:
        client (ApiClient): An authenticated API Client instance
        logo (str): The logo.
        theme (dict): The theme used for External Applications in this org.
        managedUserService (str): The external service that is managing the user accounts.
        passwordsDisabled (bool): Whether or not passwords are disabled for this organization's domain.
        externalServiceForRoles (str): The external service that is managing the user roles.
        exp (str): The logged-out experiment arm assigned to the visitor, if any.
        freeTierSignup (bool): Whether that arm grants the free tier at sign-up (not a paid-path sign-up).
        abacusaibotLiteSignup (bool): Whether AbacusAI Bot sign-ups go to the lightweight /app/signup page.
        funnelSignin (bool): Whether the sign-in page may take Abacus Funnel's name (the Funnel is on for everyone).
    """

    def __init__(
        self,
        client,
        logo=None,
        theme=None,
        managedUserService=None,
        passwordsDisabled=None,
        externalServiceForRoles=None,
        exp=None,
        freeTierSignup=None,
        abacusaibotLiteSignup=None,
        funnelSignin=None,
    ):
        super().__init__(client, None)
        self.logo = logo
        self.theme = theme
        self.managed_user_service = managedUserService
        self.passwords_disabled = passwordsDisabled
        self.external_service_for_roles = externalServiceForRoles
        self.exp = exp
        self.free_tier_signup = freeTierSignup
        self.abacusaibot_lite_signup = abacusaibotLiteSignup
        self.funnel_signin = funnelSignin
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'logo': repr(self.logo),
            f'theme': repr(self.theme),
            f'managed_user_service': repr(self.managed_user_service),
            f'passwords_disabled': repr(self.passwords_disabled),
            f'external_service_for_roles': repr(self.external_service_for_roles),
            f'exp': repr(self.exp),
            f'free_tier_signup': repr(self.free_tier_signup),
            f'abacusaibot_lite_signup': repr(self.abacusaibot_lite_signup),
            f'funnel_signin': repr(self.funnel_signin),
        }
        class_name = "OrganizationExternalApplicationSettings"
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
            'logo': self.logo,
            'theme': self.theme,
            'managed_user_service': self.managed_user_service,
            'passwords_disabled': self.passwords_disabled,
            'external_service_for_roles': self.external_service_for_roles,
            'exp': self.exp,
            'free_tier_signup': self.free_tier_signup,
            'abacusaibot_lite_signup': self.abacusaibot_lite_signup,
            'funnel_signin': self.funnel_signin,
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
