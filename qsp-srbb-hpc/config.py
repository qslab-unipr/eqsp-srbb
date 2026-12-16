import pennylane as qml


def set_device(n_qubit: int, device_type: str ='sim'):
    if device_type == 'sim':
        dev = qml.device('default.qubit', wires = n_qubit)

    else:
        raise ValueError(f"Device type not recognized: {device_type}")

    return dev
