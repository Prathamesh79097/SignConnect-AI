
package com.signconnect.service;

import org.springframework.security.crypto.password.PasswordEncoder;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import com.signconnect.dto.RegisterRequest;
import com.signconnect.dto.LoginRequest;
import com.signconnect.dto.LoginResponse;

import com.signconnect.entity.User;

import com.signconnect.exception.EmailAlreadyExistsException;
import com.signconnect.exception.InvalidCredentialsException;

import com.signconnect.repository.UserRepository;

@Service
public class UserService {

    private final UserRepository userRepository;
    private final PasswordEncoder passwordEncoder;
    private final JwtService jwtService;

    public UserService(
            UserRepository userRepository,
            PasswordEncoder passwordEncoder,
            JwtService jwtService) {

        this.userRepository = userRepository;
        this.passwordEncoder = passwordEncoder;
        this.jwtService = jwtService;
    }

    // USER REGISTRATION

    @Transactional
    public User registerUser(RegisterRequest request) {

        String email = request.email().trim().toLowerCase();

        if (userRepository.existsByEmail(email)) {
            throw new EmailAlreadyExistsException(
                    "Email is already registered"
            );
        }

        User user = new User();

        user.setFullName(request.fullName().trim());
        user.setEmail(email);
        user.setPasswordHash(
                passwordEncoder.encode(request.password())
        );
        user.setRole("USER");

        return userRepository.save(user);
    }

    // USER LOGIN WITH JWT

    @Transactional(readOnly = true)
    public LoginResponse login(LoginRequest request) {

        String email = request.email().trim().toLowerCase();

        User user = userRepository.findByEmail(email)
                .orElseThrow(() ->
                        new InvalidCredentialsException(
                                "Invalid email or password"
                        )
                );

        String enteredPassword = request.password();

        if (!passwordEncoder.matches(
                enteredPassword,
                user.getPasswordHash())) {

            throw new InvalidCredentialsException(
                    "Invalid email or password"
            );
        }

        String token = jwtService.generateToken(
                user.getUserId(),
                user.getEmail()
        );

        return new LoginResponse(
                "Login successful",
                user.getUserId(),
                user.getFullName(),
                user.getEmail(),
                token,
                "Bearer",
                jwtService.getExpirationSeconds()
        );
    }
}
