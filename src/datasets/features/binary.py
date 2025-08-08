import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Optional, Union

import pyarrow as pa
from datasets import config
from datasets.download.download_config import DownloadConfig
from datasets.table import array_cast
from datasets.utils.file_utils import is_local_path, xopen
from datasets.utils.py_utils import no_op_if_value_is_null, string_to_dict

if TYPE_CHECKING:
    from .features import FeatureType # noqa: F401


@dataclass
class Binary:
    """Binary/Blob [`Feature`] to handle arbitrary binary data from files.

    This feature can handle any binary file format including HTML, SAS7BDAT, ZIP, PDF,
    and other proprietary or custom binary formats.

    Input: The Binary feature accepts as input:
    - A `str`: Absolute path to the binary file (i.e. random access is allowed).
    - A `bytes` or `bytearray`: Raw binary data.
    - A `dict` with the keys:
        - `path`: String with relative or absolute path of the binary file.
        - `bytes`: Bytes content of the binary file.
        - `mime_type` (optional): MIME type of the binary data (e.g., "text/html", "application/zip").

    Output: The Binary features output data as:
    - If `decode=True` (default): Returns raw bytes
    - If `decode=False`: Returns the underlying dictionary in the format
      `{"path": file_path, "bytes": file_bytes, "mime_type": mime_type}`

    Args:
        mime_type (`str`, *optional*):
            The MIME type of the binary data (e.g., "text/html", "application/zip", "application/octet-stream").
            If not specified, defaults to "application/octet-stream".
        decode (`bool`, defaults to `True`):
            Whether to decode the binary data. If `False`, returns the underlying dictionary.

    Examples:

    ```py
    >>> from datasets import Features
    >>> import pandas as pd
    >>>
    >>> # Create a dataset with binary files
    >>> features = Features({
    ...     'html_file': Binary(mime_type="text/html"),
    ...     'sas_file': Binary(mime_type="application/x-sas-data"),
    ...     'zip_file': Binary(mime_type="application/zip"),
    ...     'any_binary': Binary()  # Generic binary
    ... })
    >>>
    >>> # Example usage with file paths
    >>> data = {
    ...     'html_file': 'path/to/file.html',
    ...     'sas_file': 'path/to/data.sas7bdat',
    ...     'zip_file': 'path/to/archive.zip',
    ...     'any_binary': b'\\x00\\x01\\x02\\x03'  # Raw bytes
    ... }
    >>>
    >>> # Access binary data
    >>> dataset[0]['html_file']  # Returns bytes if decode=True
    >>>
    >>> # Store without decoding
    >>> features = Features({'binary': Binary(decode=False)})
    >>> dataset[0]['binary']  # Returns {"path": ..., "bytes": ..., "mime_type": ...}
    ```
    """  # noqa: E501

    mime_type: Optional[str] = None
    decode: bool = True
    id: Optional[str] = field(default=None, repr=False)
    # Automatically constructed
    dtype: ClassVar[str] = "binary"
    pa_type: ClassVar[Any] = pa.struct(
        {"bytes": pa.binary(), "path": pa.string(), "mime_type": pa.string()}
    )
    _type: str = field(default="Binary", init=False, repr=False)

    def __post_init__(self):
        if self.mime_type is None:
            self.mime_type = "application/octet-stream"

    def __call__(self):
        return self.pa_type

    def encode_example(self, value: Union[str, bytes, bytearray, dict]) -> dict:
        """Encode example into a format for Arrow.

        Args:
            value (`str`, `bytes`, `bytearray`, or `dict`):
                Data passed as input to Binary feature.

        Returns:
            `dict` with "path", "bytes", and "mime_type" fields
        """
        if value is None:
            return {"path": None, "bytes": None, "mime_type": None}

        mime_type = self.mime_type

        if isinstance(value, str):
            # It's a file path
            # Try to infer MIME type from extension if not set
            if mime_type == "application/octet-stream":
                mime_type = self._infer_mime_type(value)
            return {"path": value, "bytes": None, "mime_type": mime_type}

        elif isinstance(value, (bytes, bytearray)):
            # Raw binary data
            if isinstance(value, bytearray):
                value = bytes(value)
            return {"path": None, "bytes": value, "mime_type": mime_type}

        elif isinstance(value, dict):
            # Dictionary format
            result_mime = value.get("mime_type", mime_type)

            # Handle the case where we have a path
            if value.get("path") is not None:
                # If the file exists locally, we don't duplicate the bytes
                if os.path.isfile(value["path"]):
                    if result_mime == "application/octet-stream":
                        result_mime = self._infer_mime_type(value["path"])
                    return {"bytes": None, "path": value["path"], "mime_type": result_mime}
                # Otherwise, include both path and bytes if available
                else:
                    return {
                        "bytes": value.get("bytes"),
                        "path": value.get("path"),
                        "mime_type": result_mime,
                    }

            # Just bytes, no path
            elif value.get("bytes") is not None:
                return {
                    "bytes": value.get("bytes"),
                    "path": value.get("path"),
                    "mime_type": result_mime,
                }

            else:
                raise ValueError(
                    f"A binary sample should have one of 'path' or 'bytes' "
                    f"but they are missing or None in {value}."
                )

        else:
            raise TypeError(
                f"Expected str, bytes, bytearray, or dict "
                f"for Binary feature, got {type(value)}"
            )

    def decode_example(self, value: dict, token_per_repo_id=None) -> Union[bytes, dict]:
        """Decode example binary data.

        Args:
            value (`dict`):
                A dictionary with keys:
                - `path`: String with absolute or relative file path.
                - `bytes`: The bytes of the binary file.
                - `mime_type`: MIME type of the content.
            token_per_repo_id (`dict`, *optional*):
                To access and decode files from private repositories on the Hub,
                you can pass a dictionary repo_id (`str`) -> token (`bool` or `str`).

        Returns:
            `bytes` if decode=True, otherwise the input dictionary
        """
        if not self.decode:
            return value

        if token_per_repo_id is None:
            token_per_repo_id = {}

        path, bytes_ = value.get("path"), value.get("bytes")

        if bytes_ is None:
            if path is None:
                raise ValueError(
                    f"A binary file should have one of 'path' or 'bytes' "
                    f"but both are None in {value}."  # noqa: E501
                )
            else:
                if is_local_path(path):
                    with open(path, "rb") as f:
                        return f.read()
                else:
                    # Handle remote paths (e.g., from Hub)
                    source_url = path.split("::")[-1]
                    pattern = (
                        config.HUB_DATASETS_URL
                        if source_url.startswith(config.HF_ENDPOINT)
                        else config.HUB_DATASETS_HFFS_URL
                    )
                    source_url_fields = string_to_dict(source_url, pattern)
                    token = (
                        token_per_repo_id.get(source_url_fields["repo_id"])
                        if source_url_fields is not None
                        else None
                    )
                    download_config = DownloadConfig(token=token)
                    with xopen(path, "rb", download_config=download_config) as f:
                        return f.read()
        else:
            return bytes_

    def flatten(self) -> Union["FeatureType", dict[str, "FeatureType"]]:
        """If in the decodable state, return the feature itself, otherwise flatten the feature into a dictionary."""  # noqa: E501
        from datasets.features import Value

        return (
            self
            if self.decode
            else {
                "bytes": Value("binary"),
                "path": Value("string"),
                "mime_type": Value("string"),
            }
        )

    def cast_storage(
        self, storage: Union[pa.StringArray, pa.BinaryArray, pa.StructArray]
    ) -> pa.StructArray:
        """Cast an Arrow array to the Binary arrow storage type.

        The Arrow types that can be converted to the Binary pyarrow storage type are:
        - `pa.string()` - it must contain the "path" data
        - `pa.binary()` - it must contain the binary bytes
        - `pa.struct({"bytes": pa.binary()})`
        - `pa.struct({"path": pa.string()})`
        - `pa.struct({"bytes": pa.binary(), "path": pa.string()})`
        - `pa.struct({"bytes": pa.binary(), "path": pa.string(), "mime_type": pa.string()})`

        Args:
            storage (`Union[pa.StringArray, pa.BinaryArray, pa.StructArray]`):
                PyArrow array to cast.

        Returns:
            `pa.StructArray`: Array in the Binary arrow storage type.
        """  # noqa: E501
        if pa.types.is_string(storage.type):
            # String array contains paths
            bytes_array = pa.array([None] * len(storage), type=pa.binary())
            mime_array = pa.array(
                [self._infer_mime_type(p) if p else None for p in storage.to_pylist()],
                type=pa.string(),
            )
            storage = pa.StructArray.from_arrays(
                [bytes_array, storage, mime_array],
                ["bytes", "path", "mime_type"],
                mask=storage.is_null(),
            )
        elif pa.types.is_binary(storage.type):
            # Binary array contains bytes
            path_array = pa.array([None] * len(storage), type=pa.string())
            mime_array = pa.array([self.mime_type] * len(storage), type=pa.string())
            storage = pa.StructArray.from_arrays(
                [storage, path_array, mime_array],
                ["bytes", "path", "mime_type"],
                mask=storage.is_null(),
            )
        elif pa.types.is_struct(storage.type):
            # Struct array - extract or create missing fields
            if storage.type.get_field_index("bytes") >= 0:
                bytes_array = storage.field("bytes")
            else:
                bytes_array = pa.array([None] * len(storage), type=pa.binary())

            if storage.type.get_field_index("path") >= 0:
                path_array = storage.field("path")
            else:
                path_array = pa.array([None] * len(storage), type=pa.string())

            if storage.type.get_field_index("mime_type") >= 0:
                mime_array = storage.field("mime_type")
            else:
                # Infer MIME types from paths if available
                mime_array = pa.array(
                    [
                        self._infer_mime_type(p) if p else self.mime_type
                        for p in path_array.to_pylist()
                    ],
                    type=pa.string(),
                )

            storage = pa.StructArray.from_arrays(
                [bytes_array, path_array, mime_array],
                ["bytes", "path", "mime_type"],
                mask=storage.is_null(),
            )

        return array_cast(storage, self.pa_type)

    def embed_storage(
        self, storage: pa.StructArray, token_per_repo_id=None
    ) -> pa.StructArray:
        """Embed binary files into the Arrow array.

        Args:
            storage (`pa.StructArray`):
                PyArrow array to embed.
            token_per_repo_id (`dict`, *optional*):
                Token mapping for private repositories.

        Returns:
            `pa.StructArray`: Array with embedded binary data.
        """
        if token_per_repo_id is None:
            token_per_repo_id = {}

        @no_op_if_value_is_null
        def path_to_bytes(path):
            source_url = path.split("::")[-1]
            pattern = (
                config.HUB_DATASETS_URL
                if source_url.startswith(config.HF_ENDPOINT)
                else config.HUB_DATASETS_HFFS_URL
            )
            source_url_fields = string_to_dict(source_url, pattern)
            token = (
                token_per_repo_id.get(source_url_fields["repo_id"])
                if source_url_fields is not None
                else None
            )
            download_config = DownloadConfig(token=token)
            with xopen(path, "rb", download_config=download_config) as f:
                return f.read()

        bytes_array = pa.array(
            [
                (path_to_bytes(x["path"]) if x["bytes"] is None else x["bytes"])
                if x is not None
                else None
                for x in storage.to_pylist()
            ],
            type=pa.binary(),
        )

        path_array = pa.array(
            [
                os.path.basename(path) if path is not None else None
                for path in storage.field("path").to_pylist()
            ],
            type=pa.string(),
        )

        mime_array = (
            storage.field("mime_type")
            if storage.type.get_field_index("mime_type") >= 0
            else pa.array([self.mime_type] * len(storage), type=pa.string())
        )

        storage = pa.StructArray.from_arrays(
            [bytes_array, path_array, mime_array],
            ["bytes", "path", "mime_type"],
            mask=bytes_array.is_null(),
        )

        return array_cast(storage, self.pa_type)

    def _infer_mime_type(self, path: str) -> str:
        """Infer MIME type from file extension."""
        if not path:
            return self.mime_type or "application/octet-stream"

        ext = os.path.splitext(path)[1].lower()

        # Common binary formats mapping
        mime_map = {
            ".html": "text/html",
            ".htm": "text/html",
            ".sas7bdat": "application/x-sas-data",
            ".zip": "application/zip",
            ".gz": "application/gzip",
            ".tar": "application/x-tar",
            ".7z": "application/x-7z-compressed",
            ".rar": "application/vnd.rar",
            ".pdf": "application/pdf",
            ".doc": "application/msword",
            ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",  # noqa: E501
            ".xls": "application/vnd.ms-excel",
            ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            ".ppt": "application/vnd.ms-powerpoint",
            ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",  # noqa: E501
            ".exe": "application/x-msdownload",
            ".dll": "application/x-msdownload",
            ".so": "application/x-sharedlib",
            ".dylib": "application/x-sharedlib",
            ".jar": "application/java-archive",
            ".class": "application/java-vm",
            ".db": "application/x-sqlite3",
            ".sqlite": "application/x-sqlite3",
            ".json": "application/json",
            ".xml": "application/xml",
            ".csv": "text/csv",
            ".tsv": "text/tab-separated-values",
            ".rtf": "text/rtf",
            ".parquet": "application/x-parquet",
            ".arrow": "application/x-arrow",
            ".feather": "application/x-feather",
            ".h5": "application/x-hdf",
            ".hdf5": "application/x-hdf",
            ".pkl": "application/x-pickle",
            ".pickle": "application/x-pickle",
            ".msgpack": "application/x-msgpack",
            ".bson": "application/bson",
            ".protobuf": "application/x-protobuf",
            ".pb": "application/x-protobuf",
            ".tfrecord": "application/x-tensorflow-record",
            ".npy": "application/x-numpy",
            ".npz": "application/x-numpy-compressed",
        }

        return mime_map.get(ext, self.mime_type or "application/octet-stream")


def objects_to_list_of_binary_dicts(
    objs: Union[list[str], list[bytes], list[dict]], mime_type: Optional[str] = None
) -> list[dict]:
    """Encode a list of objects into a format suitable for creating an extension array of type `Binary`."""  # noqa: E501
    if not objs:
        return objs

    from datasets.utils.py_utils import first_non_null_value

    _, obj = first_non_null_value(objs)

    if isinstance(obj, str):
        # List of file paths
        binary_feature = Binary(mime_type=mime_type)
        return [
            binary_feature.encode_example(obj) if obj is not None else None for obj in objs
        ]
    elif isinstance(obj, bytes):
        # List of raw bytes
        binary_feature = Binary(mime_type=mime_type)
        return [
            binary_feature.encode_example(obj) if obj is not None else None for obj in objs
        ]
    elif isinstance(obj, dict):
        # Already in dict format
        return objs
    else:
        raise TypeError(
            f"Expected list of str, bytes, or dict for Binary feature, "
            f"got list of {type(obj)}"
        )
