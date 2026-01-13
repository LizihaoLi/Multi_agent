from dataclasses import dataclass

import cyclonedds.idl as idl
import cyclonedds.idl.annotations as annotations
import cyclonedds.idl.types as types

@dataclass
@annotations.final
@annotations.autoid("sequential")
class MocapMsg(idl.IdlStruct, typename="mocap"):
    keypoints: types.array[types.float32, 9]

