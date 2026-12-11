"""Run a Python ROS node on Windows without passing parameters through rclpy.init().

The RoboStack rclpy build for Windows crashes (access violation) when rcl parses a
string parameter of about 64 characters or more, such as robot_description. This runner
removes --params-file and -p arguments, reads them here, and gives them to rclpy.node.Node
as parameter overrides.

Usage: python windows_node_runner.py <node executable> [--ros-args ...]
"""
import fnmatch
import importlib.metadata
import os
import sys

import yaml


class _Loader(yaml.SafeLoader):
    pass


# launch writes tuples with the python/tuple tag.
_Loader.add_constructor('tag:yaml.org,2002:python/tuple',
                        lambda loader, node: loader.construct_sequence(node))


def _flatten(prefix, value, out):
    if isinstance(value, dict):
        for key, item in value.items():
            _flatten(f'{prefix}.{key}' if prefix else str(key), item, out)
    else:
        out[prefix] = value


def _split_args(argv):
    """Return (args without parameters, list of (kind, payload))."""
    kept, params = [], []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ('--params-file', '-p', '--param') and i + 1 < len(argv):
            params.append(('file' if arg == '--params-file' else 'inline', argv[i + 1]))
            i += 2
        else:
            kept.append(arg)
            i += 1
    return kept, params


def _remap_value(args, key):
    for i, arg in enumerate(args):
        if arg in ('-r', '--remap') and i + 1 < len(args) and args[i + 1].startswith(key + ':='):
            return args[i + 1].split(':=', 1)[1]
    return None


def _load_overrides(params, node_name, namespace):
    values = {}
    fqn = '/' + '/'.join(p for p in (namespace.strip('/'), node_name) if p)
    for kind, payload in params:
        if kind == 'inline':
            name, text = payload.split(':=', 1)
            values[name] = yaml.safe_load(text)
            continue
        with open(payload, encoding='utf-8') as stream:
            document = yaml.load(stream, Loader=_Loader) or {}
        for pattern, body in document.items():
            if not isinstance(body, dict) or 'ros__parameters' not in body:
                continue
            if fnmatch.fnmatchcase(fqn, pattern) or fnmatch.fnmatchcase(
                    fqn, pattern.rstrip('/') + '/*' if pattern.endswith('/**') else pattern):
                _flatten('', body['ros__parameters'], values)
    return values


def _install_overrides(params, remap_args):
    from rclpy.node import Node
    from rclpy.parameter import Parameter

    original = Node.__init__

    def patched(self, node_name, *args, **kwargs):
        name = _remap_value(remap_args, '__node') or node_name
        namespace = _remap_value(remap_args, '__ns') or kwargs.get('namespace') or ''
        values = _load_overrides(params, name, namespace)
        overrides = list(kwargs.get('parameter_overrides') or [])
        overrides.extend(Parameter(key, value=value) for key, value in values.items())
        kwargs['parameter_overrides'] = overrides
        original(self, node_name, *args, **kwargs)

    Node.__init__ = patched

    declare = Node.declare_parameter

    def declare_parameter(self, name, value=None, *args, **kwargs):
        # Camera device 0 reads as an int but the node declares a string.
        override = self._parameter_overrides.get(name)
        if isinstance(value, str) and override is not None and not isinstance(override.value, str):
            self._parameter_overrides[name] = Parameter(name, value=str(override.value))
        return declare(self, name, value, *args, **kwargs)

    Node.declare_parameter = declare_parameter


def main():
    executable = sys.argv[1]
    args, params = _split_args(sys.argv[2:])
    stem = os.path.splitext(os.path.basename(executable))[0]
    matches = [ep for ep in importlib.metadata.entry_points(group='console_scripts')
               if ep.name == stem]
    if not matches:
        raise SystemExit(f'No console script named {stem}')
    _install_overrides(params, args)
    sys.argv = [executable] + args
    sys.exit(matches[0].load()())


if __name__ == '__main__':
    main()
