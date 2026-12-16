from typing import Optional
from config.settings import settings
from gateway.base import KYCProviderInterface
from gateway.mock_kyc_provider import MockKYCProvider
from gateway.live_kyc_provider import LiveKYCProvider


def get_kyc_provider(mode:Optional[str]=None)->KYCProviderInterface:

    selected_mode=(mode or getattr(settings,'KYC_MODE','mock')).lower().strip()

    if selected_mode=='live':
        return LiveKYCProvider()
    return MockKYCProvider()