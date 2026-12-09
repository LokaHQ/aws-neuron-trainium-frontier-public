"""Render norm restoration against the frozen late-EMA matched control."""

from pathlib import Path


def render(parent_source):
    """Insert only global norm restoration before the final shard gather."""
    helper = (Path(__file__).parent/'norm_restore.py').read_text()
    helper = helper[helper.index('@torch.no_grad()'):]
    anchor = 'class LateGroupEMA:'
    if parent_source.count(anchor) != 1:
        raise ValueError('Expected one matched-control EMA class')
    source = parent_source.replace(anchor, helper+'\n\n'+anchor, 1)
    anchor = '        shards = self.blended_shards()\n        for name, parameter in self.parameters:'
    if source.count(anchor) != 1:
        raise ValueError('Expected one finalization anchor')
    return source.replace(anchor, '        shards = self.blended_shards()\n'
                          '        shards = restore_group_norms(\n'
                          '            self.parameters, shards, self.rank, self.world_size)\n'
                          '        for name, parameter in self.parameters:', 1)
