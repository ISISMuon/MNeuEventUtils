"""
NXDL XML Schema Parser

Parses a NeXus NXDL XML definition file (e.g., NXmuonTDh.nxdl.xml) into structured
group, field, and attribute specifications.
"""

import os
import importlib.resources
import xml.etree.ElementTree as ET


DEFAULT_FILE = "NXmuonTDh.nxdl.xml"


def get_default_xml_path():
    """
    Resolve the file path to the default packaged NXmuonTDh.nxdl.xml schema file.
    :returns: the file path string to the default NXDL XML schema file.
    """
    try:
        path_str = os.path.join(os.path.dirname(os.path.abspath(__file__)), DEFAULT_FILE)
        if os.path.exists(path_str):
            return path_str
        raise RuntimeError("Default xml schema not found")
    except Exception:
        raise RuntimeError("Default xml schema crash")


class NXDLSchemaParser:
    """
    Parses an NXDL XML schema file into structured group specifications.
    :param xml_path: the file path to the NXDL XML schema file (defaults to the packaged NXmuonTDh.nxdl.xml if None).
    """

    def __init__(self, xml_path=None):
        """
        Initialize the parser and parse the NXDL XML schema file.
        :param xml_path: the file path to the NXDL XML schema file (defaults to the packaged NXmuonTDh.nxdl.xml if None).
        """
        self.xml_path = xml_path if xml_path is not None else get_default_xml_path()
        self.type_defs = {}
        self.entry_spec = {}
        self._parse()

    def _parse(self):
        """
        Parse the XML tree, collect group type definitions, and resolve the top-level NXentry specification.
        """
        tree = ET.parse(self.xml_path)
        root = tree.getroot()

        # Remove XML namespace prefixes
        for elem in root.iter():
            if '}' in elem.tag:
                elem.tag = elem.tag.split('}', 1)[1]

        entry_elem = None
        for g in root.findall('group'):
            # Collect standalone group type definitions (e.g., <group type="NXsample">)
            gtype = g.attrib.get('type')
            if gtype and 'name' not in g.attrib:
                self.type_defs[gtype] = g

            # Resolve top-level NXentry group (e.g., <group name="raw_data_1" type="NXentry">)
            if g.attrib.get('name') == 'raw_data_1' or g.attrib.get('type') == 'NXentry':
                entry_elem = g


        if entry_elem is not None:
            self.entry_spec = self._resolve_group_spec(entry_elem)

    def _resolve_group_spec(self, group_elem):
        """
        Recursively resolve a group XML element into a specification dictionary.
        :param group_elem: the XML `<group>` element to resolve.
        :returns: dictionary containing 'type', 'attributes', 'fields', and 'groups' specifications.
        """
        gtype = group_elem.attrib.get('type', 'NXobject')
        spec = {
            'type': gtype,
            'attributes': {},
            'fields': {},
            'groups': {}
        }

        # Inherit definitions from base class group type if present
        if gtype in self.type_defs and self.type_defs[gtype] != group_elem:
            parent_spec = self._resolve_group_spec(self.type_defs[gtype])
            spec['attributes'].update(parent_spec['attributes'])
            spec['fields'].update(parent_spec['fields'])
            spec['groups'].update(parent_spec['groups'])

        # Group attributes
        for attr in group_elem.findall('attribute'):
            name = attr.attrib.get('name')
            if name:
                enums = [item.attrib.get('value') for item in attr.findall('enumeration/item') if item.attrib.get('value')]
                spec['attributes'][name] = {
                    'min_occurs': attr.attrib.get('minOccurs', '0'),
                    'type': attr.attrib.get('type', 'NX_CHAR'),
                    'enumeration': enums
                }

        # Fields (Datasets)
        for field in group_elem.findall('field'):
            name = field.attrib.get('name')
            if not name:
                continue
            field_type = field.attrib.get('type', 'NX_CHAR')
            field_enums = [item.attrib.get('value') for item in field.findall('enumeration/item') if item.attrib.get('value')]
            field_attrs = {}
            for f_attr in field.findall('attribute'):
                attr_name = f_attr.attrib.get('name')
                if attr_name:
                    enums = [item.attrib.get('value') for item in f_attr.findall('enumeration/item') if item.attrib.get('value')]
                    field_attrs[attr_name] = {
                        'min_occurs': f_attr.attrib.get('minOccurs', '0'),
                        'type': f_attr.attrib.get('type', 'NX_CHAR'),
                        'enumeration': enums
                    }
            # Parse dimensions
            dims_elem = field.find('dimensions')
            dims_spec = None
            if dims_elem is not None:
                rank_attr = dims_elem.attrib.get('rank')
                dim_items = [d.attrib.get('value') for d in dims_elem.findall('dim') if d.attrib.get('value')]
                try:
                    rank_val = int(rank_attr) if rank_attr is not None else None
                except ValueError:
                    rank_val = rank_attr
                dims_spec = {
                    'rank': rank_val,
                    'dims': dim_items
                }

            spec['fields'][name] = {
                'type': field_type,
                'name_type': field.attrib.get('nameType'),
                'min_occurs': field.attrib.get('minOccurs', '0'),
                'enumeration': field_enums,
                'attributes': field_attrs,
                'dimensions': dims_spec
            }

        # Child Groups
        for grp in group_elem.findall('group'):
            group_name = grp.attrib.get('name')
            sub_type = grp.attrib.get('type')
            sub_spec = self._resolve_group_spec(grp)
            sub_spec['type'] = sub_type or sub_spec.get('type', 'NXobject')
            
            # Store subgroup spec
            key_name = group_name if group_name else sub_type
            if key_name:
                spec['groups'][key_name] = {
                    'name': group_name,
                    'type': sub_type,
                    'name_type': grp.attrib.get('nameType'),
                    'min_occurs': grp.attrib.get('minOccurs', '0'),
                    'spec': sub_spec
                }

        return spec
